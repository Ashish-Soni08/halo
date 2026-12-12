"""Hardened SQLite execution grader (v2).

A candidate query is correct when its result equals the gold query's result on the original database AND on every
usable stress copy. Stress copies change only the tables the gold query names; each copy is built twice, with rows
inserted forward and reversed:
- rows resampled from real rows and from per-column values, 1.5-3x as many (more rows than the tiny originals);
- orphan keys (id-like integers outside every existing value), so INNER vs LEFT JOIN differ;
- NULLs in any column, so COUNT(col) vs COUNT(*), IS NULL handling and NOT IN differ;
- fresh values never seen in the table (text and numbers), so dropped filters show;
- boundary rows: the gold query's own numeric and string literals (and +-1 around numbers), so > vs >= differ;
- exact duplicate rows, so DISTINCT and UNION vs UNION ALL differ.
Declared NOT NULL / PRIMARY KEY / UNIQUE / CHECK constraints are kept (rows that break them are skipped) and declared
foreign-key columns get no orphan values, so every copy is a database the schema allows.
A copy is usable when gold returns rows and the forward and reversed builds give gold the same multiset (else the gold
query itself is order- or tie-dependent there, e.g. LIMIT over ties). When the gold query has ORDER BY, the question asks for an
order, and both builds give gold the same order, the candidate's row order must match too.
"""

import contextlib
import json
import random
import re
import sqlite3

from sqlgrade import build_gretel, build_sqale, extract_sql, run  # noqa: F401  (re-exported)

N_COPIES = 6


def _norm_val(x):
    if isinstance(x, float):
        return round(x, 2)
    if isinstance(x, bool):
        return int(x)
    return x


def _rows(rows):
    return [tuple(_norm_val(x) for x in r) for r in rows]


def _key(r):
    return json.dumps(r, default=str)


def multiset(rows):
    return sorted(_rows(rows), key=_key)


def has_order_by(sql):
    # top-level ORDER BY: the last ORDER BY not followed by a closing paren of a subquery
    s = re.sub(r"'[^']*'", "''", sql)
    i = s.upper().rfind("ORDER BY")
    return i >= 0 and s[i:].count(")") <= s[i:].count("(")


ORDER_WORDS = re.compile(
    r"\b(sort|sorted|sorting|order(ed)? by|in (ascending|descending|alphabetical|chronological) order|ascending|descending|"
    r"rank|ranked|ranking|from (the )?(highest|lowest|most|least|largest|smallest|newest|oldest|latest|earliest)|"
    r"(highest|lowest|most|least|largest|smallest|newest|oldest|latest|earliest|biggest)[\w\s-]{0,20}\bfirst)\b",
    re.I,
)


def asks_order(question):
    return bool(ORDER_WORDS.search(question or ""))


def literals(sql):
    nums = [float(x) if "." in x else int(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", sql)]
    strs = [s.strip("%") for s in re.findall(r"'((?:[^']|'')*)'", sql)]
    return nums, [s for s in strs if s]


def table_names(con):
    return [
        r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    ]


def _loose_ddl(sql):
    s = re.sub(r"\bPRIMARY\s+KEY\b(\s*\([^)]*\))?(\s+AUTOINCREMENT)?", "", sql, flags=re.I)
    s = re.sub(r"\bUNIQUE\b(\s*\([^)]*\))?", "", s, flags=re.I)
    s = re.sub(r"\bNOT\s+NULL\b", "", s, flags=re.I)
    s = re.sub(r"\bCHECK\s*\((?:[^()]|\([^()]*\))*\)", "", s, flags=re.I)
    s = re.sub(r",\s*,", ",", s)
    s = re.sub(r",\s*\)", ")", s)
    s = re.sub(r"\(\s*,", "(", s)
    return s


def _stress_rows(rows, cols, nums, strs, rng, fks=()):
    colvals = list(zip(*rows, strict=True))
    numeric = [
        all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vs if v is not None)
        and any(v is not None for v in vs)
        for vs in colvals
    ]
    is_int = [numeric[j] and all(isinstance(v, int) for v in colvals[j] if v is not None) for j in range(len(cols))]
    keyish = [
        is_int[j]
        and cols[j] not in fks
        and (cols[j].lower() == "id" or cols[j].lower().endswith("id") or cols[j].lower().endswith("_key"))
        for j in range(len(cols))
    ]
    hi = [max((v for v in colvals[j] if v is not None), default=0) if numeric[j] else 0 for j in range(len(cols))]
    lo = [min((v for v in colvals[j] if v is not None), default=0) if numeric[j] else 0 for j in range(len(cols))]
    # 0/1 columns are flags: they only ever get 0, 1 or NULL
    boolish = [is_int[j] and {v for v in colvals[j] if v is not None} <= {0, 1} for j in range(len(cols))]
    # an id-like column that is unique and never NULL in the real table is treated as that table's key:
    # it stays unique and non-NULL in the copy (duplicated keys would make JOIN vs IN-subquery differ, which real data never does)
    inferred_key = [
        keyish[j] and None not in colvals[j] and len(set(colvals[j])) == len(colvals[j]) for j in range(len(cols))
    ]
    n = min(max(8, int(len(rows) * rng.uniform(1.5, 3.0))), max(len(rows) + 200, 400))
    out = []
    for _ in range(n):
        if out and rng.random() < 0.08:
            out.append(rng.choice(out))  # exact duplicate (removed below where the table has a key)
            continue
        base = list(rng.choice(rows)) if rng.random() < 0.5 else [rng.choice(vs) for vs in colvals]
        for j in range(len(cols)):
            u = rng.random()
            if boolish[j]:
                base[j] = None if u < 0.06 else (rng.choice([0, 1]) if u < 0.3 else base[j])
                continue
            if u < 0.06 and not inferred_key[j]:
                base[j] = None
            elif keyish[j] and u < 0.20:
                base[j] = int(hi[j]) + rng.randint(1000, 5000)  # orphan key
            elif numeric[j] and nums and u < 0.24:
                b = rng.choice(nums)
                base[j] = (
                    b + rng.choice([0, 0, 1, -1])
                    if is_int[j]
                    else round(float(b) + rng.choice([0, 0, 0.01, -0.01]), 2)
                )
            elif not numeric[j] and strs and u < 0.20:
                base[j] = rng.choice(strs)
            elif numeric[j] and not is_int[j] and isinstance(base[j], float) and u < 0.35:
                base[j] = round(base[j] * rng.uniform(0.5, 1.5), 2)
            elif not numeric[j] and u < 0.30:
                base[j] = f"zz_{rng.randint(0, 9999)}"  # a value the table never had
            elif numeric[j] and not keyish[j] and u < 0.32:
                base[j] = (
                    rng.randint(int(lo[j]) - 5, int(hi[j]) + 5)
                    if is_int[j]
                    else round(rng.uniform(float(lo[j]) * 0.8 - 1, float(hi[j]) * 1.2 + 1), 2)
                )
        out.append(tuple(base))
    for j in (j for j in range(len(cols)) if inferred_key[j]):
        seen, kept = set(), []
        for r in out:
            if r[j] is not None and r[j] not in seen:
                seen.add(r[j])
                kept.append(r)
        out = kept
    return out


def stress_copy(con, gold, seed, reverse=False, only_touched=False):
    rng = random.Random(seed)
    nums, strs = literals(gold)
    names = table_names(con)
    touched = {
        t for t in names if re.search(r'(?<![\w])["`\[]?' + re.escape(t) + r'["`\]]?(?![\w])', gold, flags=re.I)
    }
    new = sqlite3.connect(":memory:")
    new.execute("PRAGMA foreign_keys=OFF")
    for name, sql in con.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ):
        if only_touched and name not in touched:
            continue
        new.execute(sql)  # declared constraints stay; rows that break them are skipped (INSERT OR IGNORE)
    for (v_sql,) in con.execute("SELECT sql FROM sqlite_master WHERE type='view' AND sql IS NOT NULL"):
        with contextlib.suppress(sqlite3.Error):
            new.execute(v_sql)
    for t in names:
        if only_touched and t not in touched:
            continue
        cur = con.execute(f'SELECT * FROM "{t}"')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        if not rows:
            continue
        fks = {r[3] for r in con.execute(f'PRAGMA foreign_key_list("{t}")')}
        data = _stress_rows(rows, cols, nums, strs, rng, fks) if t in touched else rows
        if reverse:
            data = data[::-1]
        q = f'INSERT OR IGNORE INTO "{t}" VALUES ({",".join("?" * len(cols))})'
        try:
            new.executemany(q, data)
        except sqlite3.Error:
            for r in data:
                with contextlib.suppress(sqlite3.Error):
                    new.execute(q, r)
    return new


def reversed_copy(db):
    """The same rows with every table's insertion order reversed (same surviving rows, so only physical order differs)."""
    new = sqlite3.connect(":memory:")
    new.execute("PRAGMA foreign_keys=OFF")
    objs = list(
        db.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type='view'"
        )
    )
    for _typ, _name, sql in objs:
        with contextlib.suppress(sqlite3.Error):
            new.execute(sql)
    for typ, name, _sql in objs:
        if typ != "table":
            continue
        rows = db.execute(f'SELECT * FROM "{name}"').fetchall()
        if rows:
            new.executemany(f'INSERT OR IGNORE INTO "{name}" VALUES ({",".join("?" * len(rows[0]))})', rows[::-1])
    return new


class Item:
    """Holds the original DB and the usable stress copies for one gold query."""

    def __init__(self, con, gold, n_copies=N_COPIES, seed0=0, only_touched=False, question=""):
        self.con, self.gold = con, gold
        self.gold_orig = run(con, gold)
        self.ordered = has_order_by(gold) and asks_order(question)
        self.copies = []  # (db, gold_rows, order_enforced)
        for s in range(seed0 + 1, seed0 + n_copies + 1):
            try:
                f = stress_copy(con, gold, s, only_touched=only_touched)
                r = reversed_copy(f)
            except Exception:
                continue
            gf, gr = run(f, gold), run(r, gold)
            if not gf or gr is None or multiset(gf) != multiset(gr):
                continue
            self.copies.append((f, gf, self.ordered and _rows(gf) == _rows(gr)))

    @property
    def usable(self):
        return bool(self.gold_orig) and len(self.copies) >= 2

    def grade(self, sql):
        """returns (match_original, match_all)"""
        c = run(self.con, sql)
        if c is None or multiset(c) != multiset(self.gold_orig):
            return False, False
        for db, g, order in self.copies:
            c = run(db, sql)
            if c is None or multiset(c) != multiset(g):
                return True, False
            if order and _rows(c) != _rows(g):
                return True, False
        return True, True
