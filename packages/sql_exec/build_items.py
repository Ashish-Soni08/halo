"""Build the eval items: 250 from gretel test (hard classes), 250 from SQaLe-2 test (3+ tables).
Keeps an item only if gold SQL runs in SQLite and returns non-empty on the original DB and on >=1 of 2 randomised copies.
    python build_items.py                       -> items.jsonl (the submitted eval: --seed 0)
    python build_items.py --seed 1 --exclude items.jsonl --out fresh.jsonl   -> fresh items of the same kind, none shared
Both sources are test splits only; no training item comes from them (build_train.py reads the SQaLe-2 train split)."""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from sqlgrade import build_gretel, build_sqale, randomised_copy, read_jsonl, run

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0, help="shuffle seed; 0 rebuilds the submitted items")
ap.add_argument("--out", default="items.jsonl")
ap.add_argument("--exclude", default="", help="items file whose ids and gold queries are left out (for fresh items)")
ap.add_argument("--max-chars", type=int, default=60000)
ap.add_argument("--per-source", type=int, default=250)
args = ap.parse_args()
random.seed(args.seed)
EXCL = set()
if args.exclude:
    for o in read_jsonl(args.exclude):
        EXCL |= {o["id"], o["gold"].strip()}


def data(repo, local, remote):
    """the local copy we used (data/...), else the same file from the Hub"""
    p = Path(local)
    return str(p) if p.exists() else hf_hub_download(repo, remote, repo_type="dataset")


PROMPT = (
    "You are given a SQLite database.\n\n{schema}\n\nQuestion: {q}\n\n"
    "Write one SQLite query that answers the question. Reply with the query only, in a ```sql code block."
)
HARD = {"subqueries", "window functions", "multiple_joins", "set operations", "CTEs", "single join", "aggregation"}


def check(con, sql):
    g = run(con, sql)
    if not g or all(all(v is None for v in r) for r in g):
        return None
    copies = []
    for s in (1, 2):
        try:
            c = randomised_copy(con, s)
        except Exception:
            continue
        gc = run(c, sql)
        if gc:
            copies.append(s)
    return copies or None


items = []
g = pd.read_parquet(
    data(
        "gretelai/synthetic_text_to_sql",
        "data/gretel/synthetic_text_to_sql_test.snappy.parquet",
        "synthetic_text_to_sql_test.snappy.parquet",
    )
)
g = g[g.sql_complexity.isin(HARD) & g.sql.str.upper().str.startswith(("SELECT", "WITH"))].sample(
    frac=1, random_state=args.seed
)
for r in g.itertuples():
    if sum(i["source"] == "gretel" for i in items) >= args.per_source:
        break
    if f"gretel-{r.id}" in EXCL or r.sql.strip() in EXCL:
        continue
    try:
        con = build_gretel(r.sql_context)
    except Exception:
        continue
    cps = check(con, r.sql)
    if cps:
        items.append(
            {
                "id": f"gretel-{r.id}",
                "source": "gretel",
                "difficulty": r.sql_complexity,
                "domain": r.domain,
                "prompt": PROMPT.format(schema=r.sql_context, q=r.sql_prompt),
                "gold": r.sql,
                "copies": cps,
                "context": r.sql_context,
            }
        )
print("gretel", sum(i["source"] == "gretel" for i in items), flush=True)

q = pd.read_parquet(
    data(
        "trl-lab/SQaLe-2-text-to-SQL-Queries",
        "data/sqale_q/data/test-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    )
)
s = pd.read_parquet(
    data(
        "trl-lab/SQaLe-2-text-to-SQL-Schemas",
        "data/sqale_s/data/test-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    )
).set_index("schema_id")
q = q[q.number_of_relevant_tables.astype(int) >= 3].sample(frac=1, random_state=args.seed)
MAXCH = args.max_chars
dbs = {}
for r in q.itertuples():
    if sum(i["source"] == "sqale" for i in items) >= args.per_source:
        break
    if f"sqale-{r.question_id}" in EXCL or r.sql.strip() in EXCL:
        continue
    sc = s.loc[r.schema_id]
    if len(sc.full_schema) > MAXCH:
        continue
    if r.schema_id not in dbs:
        try:
            dbs[r.schema_id] = build_sqale(sc.full_schema, sc.schema_content)
        except Exception:
            dbs[r.schema_id] = None
    con = dbs[r.schema_id]
    if con is None:
        continue
    cps = check(con, r.sql)
    if cps:
        qs = r.questions if isinstance(r.questions, dict) else json.loads(r.questions)
        items.append(
            {
                "id": f"sqale-{r.question_id}",
                "source": "sqale",
                "difficulty": r.difficulty,
                "n_tables": int(sc.number_of_tables),
                "schema_id": r.schema_id,
                "prompt": PROMPT.format(schema=sc.full_schema, q=qs["verbose"]),
                "gold": r.sql,
                "copies": cps,
            }
        )
print("sqale", sum(i["source"] == "sqale" for i in items), "schemas", len(dbs), flush=True)
with open(args.out, "w", encoding="utf8") as f:
    for i in items:
        f.write(json.dumps(i) + "\n")
