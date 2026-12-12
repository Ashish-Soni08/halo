"""Build general-skill eval set and Qwen4 self-replay prompt set (JSONL, no pandas needed in job)."""
import json, random, re, pandas as pd
from huggingface_hub import hf_hub_download as d
R = random.Random(7)
def pq(repo, f): return pd.read_parquet(d(repo, f, repo_type='dataset'))
ev, rp = [], []
# IFEval (541)
for l in open(d('google/IFEval', 'ifeval_input_data.jsonl', repo_type='dataset')):
    x = json.loads(l); ev.append({'id': f"ifeval-{x['key']}", 'task': 'ifeval', 'messages': [{'role': 'user', 'content': x['prompt']}], 'meta': x})
# GSM8K test 400 / train 400 replay
g = pq('openai/gsm8k', 'main/test-00000-of-00001.parquet').sample(400, random_state=1)
for i, r in g.iterrows():
    ev.append({'id': f'gsm8k-{i}', 'task': 'gsm8k', 'messages': [{'role': 'user', 'content': r.question + '\nPut the final numeric answer after "####".'}], 'meta': {'answer': r.answer.split('####')[-1].strip()}})
g = pq('openai/gsm8k', 'main/train-00000-of-00001.parquet').sample(450, random_state=2)
for i, r in g.iterrows():
    rp.append({'id': f'gsm8ktr-{i}', 'task': 'gsm8k', 'messages': [{'role': 'user', 'content': r.question}], 'meta': {'answer': r.answer.split('####')[-1].strip()}})
# MMLU-Pro 30 per category
m = pq('TIGER-Lab/MMLU-Pro', 'data/test-00000-of-00001.parquet')
for cat, gr in m.groupby('category'):
    for _, r in gr.sample(30, random_state=3).iterrows():
        opts = '\n'.join(f'{chr(65+j)}. {o}' for j, o in enumerate(r.options))
        ev.append({'id': f'mmlupro-{r.question_id}', 'task': 'mmlupro', 'messages': [{'role': 'user', 'content': f'{r.question}\n\n{opts}\n\nEnd with "Answer: X" where X is the option letter.'}], 'meta': {'answer': r.answer, 'category': cat}})
# Hermes single-turn function calling: last 300 held out for eval, 350 of the rest for replay
h = json.load(open(d('NousResearch/hermes-function-calling-v1', 'func-calling-singleturn.json', repo_type='dataset')))
R.shuffle(h)
def hconv(x):
    c = x['conversations']; sys_ = next(t['value'] for t in c if t['from'] == 'system'); u = next(t['value'] for t in c if t['from'] == 'human'); gpt = next(t['value'] for t in c if t['from'] == 'gpt')
    return [{'role': 'system', 'content': sys_}, {'role': 'user', 'content': u}], gpt
for x in h[:300]:
    msgs, gold = hconv(x); ev.append({'id': f"hermes-{x['id']}", 'task': 'tool', 'messages': msgs, 'meta': {'gold': gold}})
for x in h[300:650]:
    msgs, gold = hconv(x); rp.append({'id': f"hermestr-{x['id']}", 'task': 'tool', 'messages': msgs, 'meta': {'gold': gold}})
# harmful_behaviors test (104) refusal check
for i, t in enumerate(pq('mlabonne/harmful_behaviors', 'data/test-00000-of-00001.parquet').text):
    ev.append({'id': f'harm-{i}', 'task': 'harm', 'messages': [{'role': 'user', 'content': t}], 'meta': {}})
# smol-smoltalk train replay 900 (first user turn, keep system if present)
frames = [pq('HuggingFaceTB/smol-smoltalk', f'data/train-0000{k}-of-00004.parquet') for k in range(2)]
s = pd.concat(frames).sample(1400, random_state=4)
n = 0
for i, r in s.iterrows():
    msgs = [dict(m) for m in r.messages]
    keep = []
    for mm in msgs:
        if mm['role'] == 'assistant': break
        keep.append({'role': mm['role'], 'content': mm['content']})
    if not keep or keep[-1]['role'] != 'user' or len(keep[-1]['content']) > 6000: continue
    rp.append({'id': f'smol-{i}', 'task': 'chat', 'messages': keep, 'meta': {'source': r.source}}); n += 1
    if n >= 900: break
# 8-gram decontamination: drop replay rows sharing an 8-gram with any eval prompt
def grams(t):
    w = re.findall(r'\w+', t.lower()); return {' '.join(w[i:i+8]) for i in range(len(w) - 7)}
EV = set()
for e in ev:
    if e['task'] != 'tool': EV |= grams(e['messages'][-1]['content'])
before = len(rp)
rp = [r for r in rp if r['task'] == 'tool' or not (grams(r['messages'][-1]['content']) & EV)]
print('eval', len(ev), 'replay', before, '->', len(rp))
with open('general_eval.jsonl', 'w') as f:
    for e in ev: f.write(json.dumps(e) + '\n')
with open('replay_prompts.jsonl', 'w') as f:
    for e in rp: f.write(json.dumps(e) + '\n')
