"""Hint-conditioned rationalization prompts: Qwen4 re-solves train items with the dataset's reference
solution in the prompt; correct replies are later trained WITHOUT the hint."""
import json, collections, random, sys
sys.path.insert(0, '.')
from grade import from_medcalc, user_prompt, SYSTEM
S = [json.loads(l) for l in open('runs/base2/samples_base2.jsonl')]
tr = {f"train-{json.loads(l)['Row Number']}": json.loads(l) for l in open('train_clean.jsonl')}
by = collections.defaultdict(list)
for x in S: by[x['id']].append(x)
cal = collections.defaultdict(lambda: [0, 0])
for i, v in by.items():
    c = tr[i]['Calculator Name']; cal[c][0] += len(v); cal[c][1] += sum(y['correct'] for y in v)
weak = {c for c, (n, ok) in cal.items() if ok / n < 0.75}
hard = [i for i, v in by.items() if sum(y['correct'] for y in v) <= 2]
unsampled_weak = [i for i, r in tr.items() if i not in by and r['Calculator Name'] in weak]
HINT = ("\n\nA reference solution that follows the expected scoring convention is given below. Use it to get the convention and "
        "the values right, but write your own complete solution as if you had not seen it: do not mention or quote the reference.\n\n"
        "<reference>\n{e}\n</reference>")
rows = []
for i in hard + unsampled_weak:
    r = from_medcalc(tr[i]) | {'id': i}
    rows.append({'id': i, 'task': 'hint', 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(r) + HINT.format(e=tr[i]['Ground Truth Explanation'])}], 'meta': {}})
print('weak calcs', len(weak), 'hard', len(hard), 'unsampled weak', len(unsampled_weak), 'rows', len(rows))
with open('hint_prompts.jsonl', 'w') as f:
    for x in rows: f.write(json.dumps(x) + '\n')
