"""Paired, category-stratified page bootstrap of the olmOCR-bench gain, sampling seeds pooled.

    python competition/ocr/bench_ci.py --base results/bench_base_low_s{0,1,2}.json --tuned results/bench_tuned_low_s{0,1,2}.json

Each file maps page -> [[test pass 0/1, ...]] (score_samples.py output). Overall = mean of per-category pass rates.
Pages are resampled within each category, the same draw for both arms and all seeds.
"""
import argparse, json, random, statistics

def load(paths):
    return [json.load(open(p)) for p in paths]

def overall(runs, pages_by_cat, draw):
    out = []
    for sc in runs:
        rates = []
        for c, pages in pages_by_cat.items():
            t = [x for i in draw[c] for x in sc[pages[i]][0]]
            rates.append(sum(t) / len(t))
        out.append(100 * statistics.fmean(rates))
    return statistics.fmean(out)

ap = argparse.ArgumentParser()
ap.add_argument("--base", nargs="+", required=True); ap.add_argument("--tuned", nargs="+", required=True)
ap.add_argument("--draws", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
B, T = load(a.base), load(a.tuned)
pages_by_cat = {}
for p in sorted(B[0]): pages_by_cat.setdefault(p.split("/")[0], []).append(p)
full = {c: list(range(len(v))) for c, v in pages_by_cat.items()}
point = overall(T, pages_by_cat, full) - overall(B, pages_by_cat, full)
rng = random.Random(a.seed); diffs = []
for _ in range(a.draws):
    d = {c: [rng.randrange(len(v)) for _ in v] for c, v in pages_by_cat.items()}
    diffs.append(overall(T, pages_by_cat, d) - overall(B, pages_by_cat, d))
diffs.sort()
print(json.dumps({"gain": round(point, 2), "ci95": [round(diffs[int(0.025 * a.draws)], 2), round(diffs[int(0.975 * a.draws) - 1], 2)],
                  "base": round(overall(B, pages_by_cat, full), 2), "tuned": round(overall(T, pages_by_cat, full), 2)}))
