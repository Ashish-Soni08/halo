"""Paired comparison of two eval_vllm.py runs on the Verified test: overall, per category and per calculator.

Each item's score is its mean over seeds; the 95% interval is a paired bootstrap over items (seed 0, 4,000 draws).
--exclude takes a JSON list of test ids to leave out (for example the overlaps from audit_contamination.py).

  python packages/medcalc_gptoss/compare.py --base /tmp/medcalc_base --trained /tmp/medcalc_sft1 --out results
"""
import argparse, csv, json, os, random, statistics as st, sys
from collections import defaultdict

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'medcalc_qwen4'))
from grade import from_medcalc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--trained', required=True)
ap.add_argument('--metric', default='lenient', choices=['lenient', 'correct'])
ap.add_argument('--exclude', default=None)
ap.add_argument('--draws', type=int, default=4000)
ap.add_argument('--out', default=None)
a = ap.parse_args()

csv.field_size_limit(10 ** 9)
p = hf_hub_download('nsk7153/MedCalc-Bench-Verified', 'test_data.csv', repo_type='dataset')
rows = {r['id']: r for r in (from_medcalc(x) for x in csv.DictReader(open(p, encoding='utf-8')))}
skip = set(json.load(open(a.exclude))) if a.exclude else set()


def item_means(d):
    acc = defaultdict(list)
    for line in open(os.path.join(d, 'test.jsonl')):
        x = json.loads(line); acc[x['id']].append(float(x[a.metric]))
    return {k: st.fmean(v) for k, v in acc.items()}


b, t = item_means(a.base), item_means(a.trained)
rng = random.Random(0)


def paired(ids):
    d = [t[k] - b[k] for k in ids]; n = len(d)
    bs = sorted(st.fmean(d[rng.randrange(n)] for _ in range(n)) for _ in range(a.draws))
    r1 = lambda v: round(100 * v, 1)
    return {'n': n, 'base': r1(st.fmean(b[k] for k in ids)), 'trained': r1(st.fmean(t[k] for k in ids)),
            'gain': r1(st.fmean(d)), 'lo': r1(bs[int(0.025 * a.draws)]), 'hi': r1(bs[int(0.975 * a.draws)])}


ids = sorted(k for k in rows if k not in skip and k in b and k in t)
groups = {'category': defaultdict(list), 'calculator': defaultdict(list)}
for k in ids:
    for g in groups: groups[g][rows[k][g]].append(k)
res = {'metric': a.metric, 'excluded': len(skip), 'overall': paired(ids)}
for g, m in groups.items():
    res[g] = {name: paired(v) for name, v in sorted(m.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
print(json.dumps(res['overall']))
for name, r in res['category'].items(): print(f"{name:12s} {r}")
if a.out:
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'compare_{a.metric}.json'), 'w'), indent=1)
    with open(os.path.join(a.out, f'per_calculator_{a.metric}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['calculator', 'category', 'items', 'base', 'trained', 'gain', 'ci95_lo', 'ci95_hi'])
        for name, r in res['calculator'].items():
            cat = rows[groups['calculator'][name][0]]['category']
            w.writerow([name, cat, r['n'], r['base'], r['trained'], r['gain'], r['lo'], r['hi']])
