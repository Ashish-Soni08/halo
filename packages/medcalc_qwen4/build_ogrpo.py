"""Offline GRPO groups: all K replies per item, reward = correct - 0.25*tokens/max (correct only), 0 for wrong/cut."""
import json, sys, collections
sys.path.insert(0, '.')
from grade import SYSTEM, user_prompt, from_medcalc
samples, out = sys.argv[1], sys.argv[2]
train = {f"train-{r['Row Number']}": from_medcalc(r) for r in map(json.loads, open('train_clean.jsonl'))}
g = collections.defaultdict(list)
for x in map(json.loads, open(samples)): g[x['id']].append(x)
n = 0
with open(out, 'w') as f:
    for i, xs in g.items():
        xs = [x for x in xs if x.get('finish') in ('stop', 'length')]
        rw = [(1.0 - 0.25 * min(x['completion_tokens'], 6144) / 6144) if (x['correct'] and x['finish'] == 'stop') else 0.0 for x in xs]
        if len(xs) < 2 or max(rw) - min(rw) < 0.05: continue
        r = train[i]
        f.write(json.dumps({'prompt': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(r)}],
                            'completions': [[{'role': 'assistant', 'reasoning_content': (x.get('reasoning') or '').strip(), 'content': (x.get('content') or '').strip()}] for x in xs],
                            'rewards': rw, 'id': i}) + '\n'); n += 1
print(n, 'groups with signal of', len(g))
