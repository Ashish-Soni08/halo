"""Pre-registered ship rule: paired page-bootstrap of per-test pass rate, seeds averaged per page.
usage: ship_rule.py base_low.json base_high.json tuned_low.json  (each = score_samples output merged across seeds:
{page: [[passes] per seed]})"""
import json, sys, random
bl, bh, tl = (json.load(open(p)) for p in sys.argv[1:4])
pages = sorted(set(bl) & set(bh) & set(tl))
def page_mean(d, p): return sum(sum(s) for s in d[p]) / len(d[p])   # passes per page averaged over seeds
T = {p: len(bl[p][0]) for p in pages}
def score(d, ps): return 100 * sum(page_mean(d, p) for p in ps) / sum(T[p] for p in ps)
def ci(a, b):
    rng = random.Random(0); bs = []
    for _ in range(4000):
        ps = [pages[rng.randrange(len(pages))] for _ in pages]
        bs.append(score(a, ps) - score(b, ps))
    bs.sort(); return round(score(a, pages) - score(b, pages), 2), round(bs[100], 2), round(bs[3899], 2)
r = {"pages": len(pages), "base_low": round(score(bl, pages), 2), "base_high": round(score(bh, pages), 2),
     "tuned_low": round(score(tl, pages), 2), "tuned_vs_base_low": ci(tl, bl), "tuned_vs_base_high": ci(tl, bh)}
d, lo, _ = r["tuned_vs_base_low"]; dh, loh, _ = r["tuned_vs_base_high"]
r["rule_gain_ge3_vs_low"] = d >= 3 and lo > 0
r["rule_beats_high"] = dh >= 0.5 and loh > 0
r["rule_efficiency_LB_gt_-1_vs_high"] = loh > -1   # also needs tokens/latency drop >= 30% vs base-high
print(json.dumps(r, indent=1))
