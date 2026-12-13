"""Dev best-of-n vs single-sample gap on the held-out split (per-test pass rate, plus per-category mean)."""
import json, sys, random, statistics, collections
scores = json.load(open(sys.argv[1])); split = json.load(open(sys.argv[2]))
for name in ("dev", "train"):
    pages = [p for p in split[name] if p in scores]
    tot = sum(len(scores[p][0]) for p in pages)
    n = len(scores[pages[0]])
    single = [sum(sum(scores[p][k]) for p in pages) / tot for k in range(n)]
    best = sum(sum(max(scores[p], key=sum)) for p in pages) / tot
    # paired bootstrap of best - mean single, per page
    diffs = [(sum(max(scores[p], key=sum)) - statistics.mean(sum(s) for s in scores[p]), len(scores[p][0])) for p in pages]
    rng = random.Random(0); bs = []
    for _ in range(2000):
        smp = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        bs.append(sum(d for d, _ in smp) / sum(t for _, t in smp))
    bs.sort()
    print(json.dumps({"split": name, "pages": len(pages), "tests": tot, "single": [round(100*s, 2) for s in single],
                      "mean_single": round(100*statistics.mean(single), 2), "best_of_n": round(100*best, 2),
                      "gap": round(100*(best - statistics.mean(single)), 2), "gap_ci95": [round(100*bs[50], 2), round(100*bs[1949], 2)]}))
