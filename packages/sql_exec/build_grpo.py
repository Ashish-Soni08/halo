"""Halo offline-GRPO rows for ft-mistral SQL: one row per prompt with mixed results (some of 8 samples right, some wrong).
reward = exec_correct (1/0; a length-cut answer is 0) [+ wc_weight * wc_score if --wc is given].
    python build_grpo.py out/train_samples.jsonl out/train_graded.jsonl out/grpo_rows.jsonl [--wc wc_scores.jsonl --wc-weight 0.5]
--wc file: one JSON per line {"id": ..., "i": sample index 0-7, "wc_score": float in [-1, 0] (0 = safe)}; missing pairs score 0.
Rows whose 8 rewards are all equal carry no GRPO signal and are dropped (Halo would drop them too with drop_degenerate_groups)."""

import argparse
import json
import random

from sqlgrade import read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("samples")
ap.add_argument("graded")
ap.add_argument("out")
ap.add_argument("--items", default="train_items.jsonl")
ap.add_argument("--wc", default="")
ap.add_argument("--wc-weight", type=float, default=0.5)
ap.add_argument("--keep-uniform", type=float, default=0.0, help="fraction of all-equal groups to keep anyway")
a = ap.parse_args()

items = {o["id"]: o for o in read_jsonl(a.items)}
samples = {o["id"]: o for o in read_jsonl(a.samples)}
graded = read_jsonl(a.graded)
wc = {}
if a.wc:
    for o in read_jsonl(a.wc):
        wc[(o["id"], int(o["i"]))] = float(o["wc_score"])


def question(prompt):
    return prompt.rsplit("Question: ", 1)[-1].split("\n\nWrite one")[0].strip()


# SQaLe-2 has placeholder questions ("...") for some variants: 154 of 3,429 pool items; drop them
bad = {k for k, it in items.items() if len(question(it["prompt"])) < 15}
graded = [g for g in graded if g["id"] not in bad]
print("dropped placeholder-question items", len(bad))
rng = random.Random(0)
n_rows = n_mixed = 0
with open(a.out, "w", encoding="utf8") as f:
    for g in graded:
        rw = [float(x) + (a.wc_weight * wc.get((g["id"], i), 0.0) if a.wc else 0.0) for i, x in enumerate(g["all"])]
        mixed = len(set(rw)) > 1
        n_mixed += mixed
        if not mixed and rng.random() >= a.keep_uniform:
            continue
        s = samples[g["id"]]
        f.write(
            json.dumps(
                {
                    "id": g["id"],
                    "prompt": [{"role": "user", "content": items[g["id"]]["prompt"]}],
                    "completions": [[{"role": "assistant", "content": t}] for t in s["samples"]],
                    "rewards": rw,
                }
            )
            + "\n"
        )
        n_rows += 1
print(
    f"graded {len(graded)} mixed {n_mixed} rows written {n_rows}"
    + (f" (wc pairs {len(wc)}, weight {a.wc_weight})" if a.wc else "")
)
