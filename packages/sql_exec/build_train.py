"""Training pool for ft-mistral from SQaLe-2 TRAIN split only (3 of 16 schema shards, 1,659 schemas).
Checks: no schema_id in the test split, no schema sharing >=30% of its table DDL with any test schema, no question text
equal to an eval item's. Keeps gold queries the v2 grader can use (non-empty on original + >=2 stress copies).
    python build_train.py [target]   -> train_items.jsonl"""

import json
import multiprocessing as mp
import os
import random
import re
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

from sqlgrade import build_sqale, read_jsonl
from sqlgrade2 import Item

# Local copy of trl-lab/SQaLe-2-text-to-SQL-Queries (q/) and trl-lab/SQaLe-2-text-to-SQL-Schemas (s/), train split.
# We read them from an external drive; `hf download <repo> --repo-type dataset --local-dir $SQALE_TRAIN_DIR/q` (or /s) recreates it.
G = os.environ.get("SQALE_TRAIN_DIR", "G:/sqlkill_data")
MAXCH = 40000
PROMPT = (
    "You are given a SQLite database.\n\n{schema}\n\nQuestion: {q}\n\n"
    "Write one SQLite query that answers the question. Reply with the query only, in a ```sql code block."
)
VARIANTS = ["verbose"] * 4 + [
    "casual",
    "structured",
    "requirements_list",
    "spelling_grammar_mistakes",
    "evidence_supported",
    "short_high_level",
]
PER_SCHEMA = 5


def ddl_hashes(full_schema):
    stmts = re.findall(r"CREATE TABLE.*?\);", full_schema, flags=re.S | re.I)
    return {hash(re.sub(r"\s+", " ", s.strip().lower())) for s in stmts}


def work(args):
    sid, full_schema, content, rows = args
    try:
        con = build_sqale(full_schema, content)
    except Exception:
        return []
    out = []
    for r in rows:
        if len(out) >= PER_SCHEMA:
            break
        q = r["questions"].get(r["variant"])
        if not q or len(q.strip()) < 15 or q.strip() == "...":
            continue
        try:
            it = Item(con, r["sql"], question=q)
        except Exception:
            continue
        if not it.usable:
            continue
        out.append(
            {
                "id": f"sqtr-{r['question_id']}",
                "source": "sqale_train",
                "difficulty": r["difficulty"],
                "variant": r["variant"],
                "schema_id": sid,
                "n_rel_tables": int(r["number_of_relevant_tables"]),
                "prompt": PROMPT.format(schema=full_schema, q=q),
                "gold": r["sql"],
            }
        )
    return out


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    rng = random.Random(0)
    test_s = pd.read_parquet("data/sqale_s/data/test-00000-of-00001.parquet", columns=["schema_id", "full_schema"])
    test_h = [ddl_hashes(s) for s in test_s.full_schema]
    test_ids = set(test_s.schema_id)
    evq = {
        o["prompt"].rsplit("Question: ", 1)[-1].split("\n\nWrite one")[0].strip().lower()
        for o in read_jsonl("items.jsonl")
    }
    q = pd.read_parquet(f"{G}/q/data/train-00000-of-00001.parquet")
    q = q[(q.difficulty != "simple") & (q.number_of_relevant_tables >= 2)]
    jobs, dropped = [], {"test_id": 0, "ddl": 0, "long": 0}
    for i in range(3):
        s = pq.read_table(f"{G}/s/data/train-0000{i}-of-00016.parquet").to_pandas()
        for r in s.itertuples():
            if r.schema_id in test_ids:
                dropped["test_id"] += 1
                continue
            if len(r.full_schema) > MAXCH:
                dropped["long"] += 1
                continue
            h = ddl_hashes(r.full_schema)
            if h and any(len(h & t) / len(h) >= 0.3 for t in test_h):
                dropped["ddl"] += 1
                continue
            rows = q[q.schema_id == r.schema_id].sample(frac=1, random_state=rng.randrange(1 << 30)).to_dict("records")
            for x in rows:
                x["variant"] = rng.choice(VARIANTS)
            rows = [x for x in rows if (x["questions"].get(x["variant"]) or "").strip().lower() not in evq]
            if rows:
                jobs.append((r.schema_id, r.full_schema, r.schema_content, rows[: PER_SCHEMA * 3]))
    print("schemas kept", len(jobs), "dropped", dropped, flush=True)
    rng.shuffle(jobs)
    t0, n = time.time(), 0
    with mp.Pool(4) as pool, open("train_items.jsonl", "w", encoding="utf8") as f:
        for out in pool.imap_unordered(work, jobs, chunksize=2):
            for o in out:
                f.write(json.dumps(o) + "\n")
            n += len(out)
            if n >= target:
                pool.terminate()
                break
    print("items", n, "in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
