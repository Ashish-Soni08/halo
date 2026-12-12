"""Grade training samples with the v2 grader (4 processes, grouped by schema so each DB is built once).
    python grade_train.py out/train_samples.jsonl  -> out/train_graded.jsonl (id, all[8], greedy, finish[])
A truncated answer (finish == length) scores 0."""

import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import pandas as pd
import pyarrow.parquet as pq

from sqlgrade import build_sqale, extract_sql, read_jsonl
from sqlgrade2 import Item

# Local copy of trl-lab/SQaLe-2-text-to-SQL-Queries (q/) and trl-lab/SQaLe-2-text-to-SQL-Schemas (s/), train split.
# We read them from an external drive; `hf download <repo> --repo-type dataset --local-dir $SQALE_TRAIN_DIR/q` (or /s) recreates it.
G = os.environ.get("SQALE_TRAIN_DIR", "G:/sqlkill_data")


def question(prompt):
    return prompt.rsplit("Question: ", 1)[-1].split("\n\nWrite one SQLite query")[0]


def work(args):
    full_schema, content, group = args
    con = build_sqale(full_schema, content)
    out = []
    for it, r in group:
        item = Item(con, it["gold"], question=question(it["prompt"]))
        res = [item.grade(extract_sql(t))[1] and f != "length" for t, f in zip(r["samples"], r["finish"], strict=True)]
        out.append(
            {
                "id": it["id"],
                "all": res,
                "greedy": item.grade(extract_sql(r["greedy"]))[1],
                "finish": r["finish"],
                "n_tokens": r["n_tokens"],
            }
        )
    return out


def main(path):
    items = {o["id"]: o for o in read_jsonl(sys.argv[2] if len(sys.argv) > 2 else "train_items.jsonl")}
    rows = read_jsonl(path)
    by_schema = defaultdict(list)
    for r in rows:
        it = items[r["id"]]
        by_schema[it["schema_id"]].append((it, r))
    jobs = []
    for i in range(3):
        s = pq.read_table(f"{G}/s/data/train-0000{i}-of-00016.parquet").to_pandas()
        for x in s.itertuples():
            if x.schema_id in by_schema:
                jobs.append((x.full_schema, x.schema_content, by_schema[x.schema_id]))
    t0, out = time.time(), []
    with mp.Pool(4) as pool:
        for o in pool.imap_unordered(work, jobs):
            out += o
            if len(out) % 500 < len(o):
                print(len(out), round(time.time() - t0), flush=True)
    dst = path.replace("_samples", "_graded")
    with open(dst, "w", encoding="utf8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    df = pd.DataFrame(out)
    k = df["all"].map(sum)
    print(
        f"items {len(df)} pass@1 {100 * k.sum() / (8 * len(df)):.1f} greedy {100 * df.greedy.mean():.1f} "
        f"mixed {100 * ((k > 0) & (k < 8)).mean():.1f}% all-wrong {100 * (k == 0).mean():.1f}% all-right {100 * (k == 8).mean():.1f}%"
    )


if __name__ == "__main__":
    main(sys.argv[1])
