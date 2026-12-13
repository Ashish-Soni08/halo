"""SQLite execution grader: build a database, make re-randomised copies, compare result sets."""

import json
import random
import re
import sqlite3


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_gretel(context: str) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.executescript(context)
    return con


def build_sqale(full_schema: str, content: str) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.execute("PRAGMA foreign_keys=OFF")
    con.executescript(full_schema)
    data = json.loads(content)
    for table, rows in data.items():
        if not rows:
            continue
        cols = list(rows[0].keys())
        q = f'INSERT INTO "{table}" ({",".join(chr(34) + c + chr(34) for c in cols)}) VALUES ({",".join("?" * len(cols))})'
        con.executemany(q, [tuple(r.get(c) for c in cols) for r in rows])
    return con


def tables(con):
    return [
        r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    ]


def randomised_copy(con: sqlite3.Connection, seed: int) -> sqlite3.Connection:
    """Same schema; each column resampled from its own values (numbers jittered), 1-2x the rows.
    Join keys stay inside each column's value set, so joins still match some rows."""
    rng = random.Random(seed)
    new = sqlite3.connect(":memory:")
    new.execute("PRAGMA foreign_keys=OFF")
    for (sql,) in con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ):
        # drop UNIQUE/PRIMARY KEY constraints so resampled rows insert
        s = re.sub(r"\bPRIMARY\s+KEY\b(\s*\([^)]*\))?", "", sql, flags=re.I)
        s = re.sub(r"\bUNIQUE\b(\s*\([^)]*\))?", "", s, flags=re.I)
        s = re.sub(r",\s*\)", ")", s)
        try:
            new.execute(s)
        except sqlite3.Error:
            new.execute(sql)
    for t in tables(con):
        cur = con.execute(f'SELECT * FROM "{t}"')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        if not rows:
            continue
        colvals = list(zip(*rows, strict=True))
        n = max(3, int(len(rows) * rng.uniform(1.0, 2.0)))
        out = []
        for _ in range(n):
            r = []
            for vals in colvals:
                v = rng.choice(vals)
                if isinstance(v, float):
                    v = round(v * rng.uniform(0.5, 1.5), 2)
                elif isinstance(v, int) and not isinstance(v, bool) and rng.random() < 0.3 and len(set(vals)) > 3:
                    v = rng.choice(vals) + rng.randint(-2, 2)
                r.append(v)
            out.append(tuple(r))
        new.executemany(f'INSERT INTO "{t}" VALUES ({",".join("?" * len(cols))})', out)
    return new


_READ_ONLY_ACTIONS = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)


def _read_only(action, *_):
    # Model SQL is untrusted: refuse writes, ATTACH, PRAGMA and VACUUM INTO so an answer can neither
    # change the database later answers are graded on nor create files on the host.
    return sqlite3.SQLITE_OK if action in _READ_ONLY_ACTIONS else sqlite3.SQLITE_DENY


def run(con, sql, limit=20000, timeout_steps=5_000_000):
    n = [0]

    def prog():
        n[0] += 1
        return 1 if n[0] > timeout_steps // 1000 else 0

    con.set_progress_handler(prog, 1000)
    con.set_authorizer(_read_only)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(limit + 1)
        return rows if len(rows) <= limit else None
    except Exception:
        return None
    finally:
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)


def norm(rows):
    def v(x):
        if isinstance(x, float):
            return round(x, 2)
        if isinstance(x, bool):
            return int(x)
        return x

    out = [tuple(v(x) for x in r) for r in rows]
    return sorted(out, key=lambda r: json.dumps(r, default=str))


def same(a, b):
    return a is not None and b is not None and norm(a) == norm(b)


def extract_sql(text: str) -> str:
    m = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", text, flags=re.S | re.I)
    s = m[-1] if m else text
    return s.strip().rstrip(";").strip()
