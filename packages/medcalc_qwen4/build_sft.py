"""Build RFT SFT rows: for each train item keep the shortest correct sampled reply (reasoning + answer)."""
import json, sys, random
sys.path.insert(0, '.')
from grade import SYSTEM, user_prompt, from_medcalc
samples, out = sys.argv[1], sys.argv[2]
max_tok = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
train = {f"train-{r['Row Number']}": from_medcalc(r) for r in map(json.loads, open('train_clean.jsonl'))}
best = {}
for x in map(json.loads, open(samples)):
    if not x['correct'] or x.get('finish') != 'stop' or x['completion_tokens'] > max_tok: continue
    if x['id'] not in best or x['completion_tokens'] < best[x['id']]['completion_tokens']: best[x['id']] = x
rows = []
for i, x in best.items():
    r = train[i]
    rows.append({'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(r)},
                              {'role': 'assistant', 'reasoning_content': x['reasoning'].strip(), 'content': x['content'].strip()}],
                 'id': i, 'calculator': r['calculator']})
random.Random(0).shuffle(rows)
with open(out, 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
print(len(train), 'train items;', len(rows), 'rows kept')
