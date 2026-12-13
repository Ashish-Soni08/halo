"""Overlap audit between the eval sets and everything the model trained on.

    python packages/sql_exec/contamination_audit.py --eval items.jsonl --train rows1.jsonl rows2.jsonl ... [--spider]

Train files hold items or GRPO rows (prompt as text or as a chat list). Per eval item it checks: same schema (SQaLe
schema id, or the same set of CREATE TABLE statements), same question after normalization, any shared word 8-gram
in the question, and the gold query appearing among training golds. --spider adds the same checks for Spider dev
(downloaded from the Hub mirror HAL-9001/spider-databases).
"""

import argparse
import json
import re
import zipfile
from collections import Counter

from huggingface_hub import hf_hub_download

GRAM = 8


def prompt_text(row):
    p = row["prompt"]
    return p if isinstance(p, str) else p[-1]["content"]


def question(text):
    return text.rsplit("Question: ", 1)[-1].split("\n\nWrite one SQLite query")[0]


def schema_key(text):
    body = text.split("You are given a SQLite database.\n\n", 1)[-1].rsplit("\n\nQuestion: ", 1)[0]
    tables = re.findall(r"create\s+table\s+[\"`\[]?(\w+)", body, re.I)
    return tuple(sorted(t.lower() for t in tables))


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def grams(s):
    w = norm(s).split()
    return {tuple(w[i : i + GRAM]) for i in range(len(w) - GRAM + 1)}


def schema_id(row):
    m = re.search(r"schema_\d+", row.get("id", ""))
    return row.get("schema_id") or (m.group(0) if m else None)


def audit(evals, train):
    t_q = {norm(question(prompt_text(r))) for r in train}
    t_g = set().union(*(grams(question(prompt_text(r))) for r in train))
    t_sid = {schema_id(r) for r in train} - {None}
    t_sk = {schema_key(prompt_text(r)) for r in train}
    t_gold = {norm(r["gold"]) for r in train if r.get("gold")}
    hits = Counter()
    examples = []
    for e in evals:
        text = prompt_text(e)
        q = question(text)
        f = {
            "same_schema_id": schema_id(e) in t_sid,
            "same_tables": schema_key(text) in t_sk,
            "same_question": norm(q) in t_q,
            "shared_8gram": bool(grams(q) & t_g),
            "same_gold": norm(e.get("gold", "")) in t_gold,
        }
        hits.update({k: int(v) for k, v in f.items()})
        if f["same_question"] or f["same_gold"] or f["same_schema_id"]:
            examples.append({"id": e.get("id"), **f})
    return {"items": len(evals), **dict(hits), "examples": examples[:20]}


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf8")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--spider", action="store_true")
    args = ap.parse_args()
    train = [r for p in args.train for r in read(p)]
    evals = read(args.eval)
    report = {"train_rows": len(train), "train_unique_questions": len({norm(question(prompt_text(r))) for r in train})}
    for src in sorted({e["source"] for e in evals}):
        report[f"eval_{src}"] = audit([e for e in evals if e["source"] == src], train)
    if args.spider:
        with zipfile.ZipFile(
            hf_hub_download("HAL-9001/spider-databases", "spider_data.zip", repo_type="dataset")
        ) as z:
            dev = json.loads(z.read("spider_data/dev.json"))
        rows = [
            {"id": f"spider-{k}", "prompt": f"Question: {ex['question']}", "gold": ex["query"]}
            for k, ex in enumerate(dev)
        ]
        report["spider_dev"] = audit(rows, train)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
