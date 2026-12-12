"""Turn base Qwen4 replies to general prompts into SFT replay rows (self-replay, filtered)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__)); os.environ.setdefault('IFE_DIR', '/nonexistent')
import re
from grade_general import calls, num  # noqa
P = {e['id']: e for e in map(json.loads, open('replay_prompts.jsonl'))}
out, stat = [], {}
for r in map(json.loads, open('runs/gen_base/gen_replay_prompts.jsonl')):
    e = P[r['id']]; t = r.get('content') or ''
    ok = r.get('finish') == 'stop' and r['completion_tokens'] <= 4096 and t.strip()
    if ok and e['task'] == 'gsm8k': ok = num(t) is not None and abs(num(t) - num(e['meta']['answer'])) < 1e-6
    if ok and e['task'] == 'tool':
        g, p = calls(e['meta']['gold']), calls(t)
        ok = bool(p) and 'BAD' not in p and sorted(json.loads(x)['name'] for x in p) == sorted(json.loads(x)['name'] for x in g if x != 'BAD')
    stat.setdefault(e['task'], [0, 0]); stat[e['task']][0] += 1; stat[e['task']][1] += bool(ok)
    if ok:
        a = {'role': 'assistant', 'content': t}
        if r.get('reasoning'): a['reasoning_content'] = r['reasoning']
        out.append({'messages': e['messages'] + [a], 'source': 'replay-' + e['task']})
print(stat, len(out))
with open('replay_sft.jsonl', 'w') as f:
    for x in out: f.write(json.dumps(x) + '\n')
