"""Overlap audit: training rows' patient notes against the Verified test notes and the fresh generated notes.

Notes are lowercased, non-alphanumerics become spaces; an item counts as overlapping when any 13-word run of its note
occurs in a training note. Reports exact matches, the share of each item's 13-grams found in its best-matching training
note, and whether that training row asks the same question. Writes overlap ids for compare.py --exclude.

  python packages/medcalc_gptoss/audit_contamination.py --train train.jsonl --out results

--fresh_seeds audits generated sets at more generator seeds. --general takes a JSONL of general-check prompts (rows with
`messages`) and checks every training row's user turn, the gpt-oss self-replay rows included, against them: exact match
after normalization and any shared 13-word run.
"""
import argparse, csv, json, os, random, re, sys
from collections import defaultdict

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'medcalc_qwen4'))
from grade import from_medcalc  # noqa: E402
import gen_fresh  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--train', required=True, help='SFT rows (messages); the user turn is "<note>\\n\\nQuestion: <q>"')
ap.add_argument('--n', type=int, default=13)
ap.add_argument('--out', default='results')
ap.add_argument('--fresh_seeds', default='2026')
ap.add_argument('--general', default=None)
a = ap.parse_args()
words = lambda s: re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split()

grams, train_q, train_notes, train_users = defaultdict(set), {}, set(), []
for i, line in enumerate(open(a.train, encoding='utf-8')):
    u = next(m['content'] for m in json.loads(line)['messages'] if m['role'] == 'user')
    train_users.append(u)
    note, sep, q = u.partition('\n\nQuestion: ')
    if not sep: continue  # replay rows carry no patient note
    w = words(note); train_notes.add(' '.join(w)); train_q[i] = ' '.join(words(q)[:8])
    for j in range(len(w) - a.n + 1): grams[' '.join(w[j:j + a.n])].add(i)

csv.field_size_limit(10 ** 9)
p = hf_hub_download('nsk7153/MedCalc-Bench-Verified', 'test_data.csv', repo_type='dataset', revision='58fc3de568bfc53a68f32327e58f60dc6eaa17f8')  # pinned
sets = {'test': [from_medcalc(r) for r in csv.DictReader(open(p, encoding='utf-8'))]}
for seed in map(int, a.fresh_seeds.split(',')):
    r, key = random.Random(seed), 'fresh' if seed == 2026 else f'fresh{seed}'
    sets[key] = []
    for i in range(380):
        name, note, q, gt = gen_fresh.CALCS[i % len(gen_fresh.CALCS)](r)
        sets[key].append({'id': f'fresh-{seed}-{i}', 'note': note, 'question': q})

report = {'train_rows_with_notes': len(train_q), 'n': a.n}
os.makedirs(a.out, exist_ok=True)
for name, items in sets.items():
    exact, hits = 0, []
    for it in items:
        w = words(it['note']); exact += ' '.join(w) in train_notes
        count = defaultdict(int)
        for j in range(len(w) - a.n + 1):
            for i in grams.get(' '.join(w[j:j + a.n]), ()): count[i] += 1
        if count:
            i, c = max(count.items(), key=lambda kv: kv[1])
            hits.append({'id': it['id'], 'share': round(c / max(1, len(w) - a.n + 1), 3), 'train_row': i,
                         'same_question': ' '.join(words(it['question'])[:8]) == train_q[i]})
    report[name] = {'items': len(items), 'exact_note_match': exact, 'any_shared_ngram': len(hits),
                    'share_ge_50pct': sorted((h for h in hits if h['share'] >= 0.5), key=lambda h: h['id']),
                    'same_question_and_share_ge_10pct': sum(h['same_question'] and h['share'] >= 0.1 for h in hits)}
    json.dump([h['id'] for h in hits], open(os.path.join(a.out, f'overlap_ids_{name}.json'), 'w'))
if a.general:
    gen = [json.loads(l) for l in open(a.general, encoding='utf-8')]
    ggrams, gexact = defaultdict(set), {}
    for k, g in enumerate(gen):
        w = words(' '.join(m['content'] for m in g['messages'] if m['role'] == 'user'))
        gexact[' '.join(w)] = k
        for j in range(len(w) - a.n + 1): ggrams[' '.join(w[j:j + a.n])].add(k)
    hits = []
    for i, u in enumerate(train_users):
        w = words(u)
        shared = {k for j in range(len(w) - a.n + 1) for k in ggrams.get(' '.join(w[j:j + a.n]), ())}
        if ' '.join(w) in gexact or shared:
            hits.append({'train_row': i, 'exact': ' '.join(w) in gexact, 'general_items': sorted(shared)[:5],
                         'general_ids': [gen[k].get('id') for k in sorted(shared)[:5]]})
    report['general'] = {'items': len(gen), 'train_rows': len(train_users), 'exact_match': sum(h['exact'] for h in hits),
                         'rows_sharing_a_13gram': len(hits), 'hits': hits[:50]}
json.dump(report, open(os.path.join(a.out, 'contamination_audit.json'), 'w'), indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ('share_ge_50pct', 'hits')}) for k, v in report.items()}, indent=1))
