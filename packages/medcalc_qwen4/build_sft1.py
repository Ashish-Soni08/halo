"""SFT mix v1: hint-rationalized traces (trained WITHOUT the hint) + RFT self-samples + general self-replay."""
import json, collections, random, re, sys
sys.path.insert(0, '.')
from grade import grade, from_medcalc, user_prompt, SYSTEM
R_ = random.Random(11)
tr = {f"train-{json.loads(l)['Row Number']}": json.loads(l) for l in open('train_clean.jsonl')}
pat = re.compile(r'reference|provided solution|the hint|given solution|expected (scoring )?convention|<reference>|as (shown|given) (above|below)', re.I)
def row(i, x, src):
    r = from_medcalc(tr[i]) | {'id': i}
    a = {'role': 'assistant', 'content': x['content'].strip()}
    if x.get('reasoning', '').strip(): a['reasoning_content'] = x['reasoning'].strip()
    return {'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(r)}, a], 'source': src, 'id': i}
hint = collections.defaultdict(list)
for x in map(json.loads, open('runs/hint1/gen_hint_prompts.jsonl')):
    r = from_medcalc(tr[x['id']]) | {'id': x['id']}
    if x.get('finish') == 'stop' and x['completion_tokens'] <= 4096 and grade(r, x['content'])[0] and not pat.search(x['reasoning'] + x['content']):
        hint[x['id']].append(x)
rows = [row(i, R_.choice(v), 'hint') for i, v in hint.items()]
S = [json.loads(l) for l in open('runs/base2/samples_base2.jsonl')]
by = collections.defaultdict(list)
for x in S: by[x['id']].append(x)
easy = []
for i, v in by.items():
    if i in hint: continue
    good = [x for x in v if x['correct'] and x.get('finish') == 'stop' and x['completion_tokens'] <= 4096]
    if not good: continue
    k = sum(x['correct'] for x in v)
    best = min(good, key=lambda x: x['completion_tokens'])
    (rows if k < 4 else easy).append(row(i, best, 'rft'))
R_.shuffle(easy); rows += easy[:1000]
rows += [json.loads(l) for l in open('general/replay_sft.jsonl')]
R_.shuffle(rows)
print(collections.Counter(r['source'] for r in rows), len(rows))
with open(sys.argv[1], 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
