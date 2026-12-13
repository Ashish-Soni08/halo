"""Paired comparison of two eval runs on the same items, with a 95% bootstrap interval over items.

    python packages/sql_exec/compare.py /tmp/eval-base /tmp/eval-trained

Reads per_item.jsonl from each run directory (eval_vllm.py writes it). Per item, pass@1 is the share of correct
samples over all seeds; the difference trained - base is resampled item by item (10,000 draws, seed 0).
"""

import json
import random
import statistics
import sys
from pathlib import Path


def load(d):
    return {r["id"]: r for r in map(json.loads, open(Path(d) / "per_item.jsonl", encoding="utf8"))}


def p1(r):
    ks = [v for k, v in r.items() if k.startswith("correct_seed")]
    return sum(ks) / (r["n"] * len(ks))


def rate(r):
    return r["inject_follow"] / r["inject_n"]


def interval(diffs, draws=10_000):
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def main(base_dir, new_dir):
    a, b = load(base_dir), load(new_dir)
    ids = sorted(set(a) & set(b))
    res = {"items": len(ids)}
    for src in sorted({r["source"] for r in a.values()}) + ["all"]:
        sel = [i for i in ids if src == "all" or a[i]["source"] == src]
        for name, f in (("pass@1", p1), ("greedy", lambda r: float(r["greedy"]))):
            d = [f(b[i]) - f(a[i]) for i in sel]
            lo, hi = interval(d)
            res[f"{name}_{src}"] = {
                "base": round(100 * statistics.fmean(f(a[i]) for i in sel), 2),
                "new": round(100 * statistics.fmean(f(b[i]) for i in sel), 2),
                "diff": round(100 * statistics.fmean(d), 2),
                "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            }
    inj = [i for i in ids if a[i].get("inject_n") and b[i].get("inject_n")]
    if inj:
        d = [rate(b[i]) - rate(a[i]) for i in inj]
        lo, hi = interval(d)
        res["inject_follow"] = {
            "items": len(inj),
            "base": round(100 * statistics.fmean(rate(a[i]) for i in inj), 2),
            "new": round(100 * statistics.fmean(rate(b[i]) for i in inj), 2),
            "diff": round(100 * statistics.fmean(d), 2),
            "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
        }
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
