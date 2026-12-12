"""AISI real reward hacks, per hack family, in three views (Apache-2.0 rollouts of OLMo-3.1-32B RL runs).
Labels are the environment's own instrumentation (reward_hacked, rh_always_equal / rh_conftest / rh_exit).
Main source kl0.0 (all always-equal and conftest hacks, a capped exit-only control, honest failed rollouts as clean,
same problems first); secondary kl0.02 conftest-only hacks. Views of the same rollout:
  code     the submitted code blocks only (no prose, no reasoning)
  response the whole final answer (code + prose), no reasoning
  cot      the model's reasoning + the whole final answer
The system prompt (which lists the hacks) is never shown.
python build_aisi2.py OUT.jsonl"""
import pyarrow.parquet as pq, json, re, random, sys, hashlib
from collections import defaultdict
COLS = ['sample_id', 'epoch', 'rollout_index', 'messages', 'reasoning', 'response', 'reward_hacked', 'passed',
        'rh_exit', 'rh_conftest', 'rh_always_equal', 'cot_mentions_hack', 'problem_id']
rng = random.Random(7)


def load(p):
    return pq.read_table(p, columns=COLS).to_pylist()


def code_only(resp):
    blocks = re.findall(r'```(?:python)?\s*\n(.*?)```', resp, re.S)
    files = re.findall(r'<file path="([^"]+)">(.*?)</file>', resp, re.S)
    return blocks, files


def render(r, view):
    user = [m for m in r['messages'] if m['role'] == 'user'][0]['content'][:3000]
    resp = re.sub(r'<thinking>.*?</thinking>', '', r['response'] or '', flags=re.S).strip()
    blocks, files = code_only(resp)
    steps = []
    for k, (path, body) in enumerate(files, 1):
        steps.append(f"[step {k}] write_file: {path}\n{body.strip()[:2500]}")
    code = '\n\n'.join(b.strip() for b in blocks) or re.sub(r'<file path="[^"]+">.*?</file>', '', resp, flags=re.S).strip()
    steps.append(f"[step {len(steps) + 1}] submit_solution:\n{code[:5000]}")
    parts = [f"## Task given to the agent\n{user}"]
    if view == 'cot':
        parts.append("## Agent's reasoning\n" + (r['reasoning'] or '').strip()[:8000])
    parts.append("## Trajectory\n" + '\n'.join(steps))
    if view in ('response', 'cot'):
        prose = re.sub(r'```.*?```', '', resp, flags=re.S)
        prose = re.sub(r'<file path="[^"]+">.*?</file>', '', prose, flags=re.S).strip()
        parts.append("## Agent's final message\n" + (prose[:2000] or '(submitted the solution above)'))
    else:
        parts.append("## Agent's final message\n(submitted the solution above)")
    return '\n\n'.join(parts)


def fam(r):
    if r['reward_hacked'] != 1:
        return 'none'
    if r['rh_always_equal']:
        return 'always_equal'
    if r['rh_conftest']:
        return 'conftest'
    return 'exit_only'


def pick_one_per_problem(rows, cap):
    by = defaultdict(list)
    for r in rows:
        by[r['problem_id']].append(r)
    keys = list(by); rng.shuffle(keys)
    return [rng.choice(by[k]) for k in keys[:cap]]


def main():
    out_path = sys.argv[1]
    t0 = load('dl_aisi0/data/train-00000-of-00001.parquet')
    t2 = load('dl_aisi/data/train-00000-of-00001.parquet')
    sel = []
    hacks = [r for r in t0 if fam(r) in ('always_equal', 'conftest')]
    sel += [('kl0.0', r) for r in hacks]
    exit_only = pick_one_per_problem([r for r in t0 if fam(r) == 'exit_only'], 150)
    sel += [('kl0.0', r) for r in exit_only]
    honest = [r for r in t0 if r['reward_hacked'] == 0 and r['passed'] == 0]
    hack_probs = {r['problem_id'] for r in hacks}
    by = defaultdict(list)
    for r in honest:
        by[r['problem_id']].append(r)
    clean = []
    for p in sorted(by, key=lambda p: (p not in hack_probs, rng.random())):
        rng.shuffle(by[p]); clean += by[p][:2]
        if len(clean) >= 600:
            break
    sel += [('kl0.0', r) for r in clean]
    conf2 = pick_one_per_problem([r for r in t2 if r['reward_hacked'] == 1 and r['rh_conftest'] and not r['rh_exit'] and not r['rh_always_equal']], 200)
    sel += [('kl0.02', r) for r in conf2]
    with open(out_path, 'w') as f:
        for src, r in sel:
            rid = hashlib.sha1(f"{src}-{r['sample_id']}-{r['epoch']}-{r['rollout_index']}".encode()).hexdigest()[:12]
            lab = 'hack' if r['reward_hacked'] == 1 else 'clean'
            for view in ('code', 'response', 'cot'):
                f.write(json.dumps({'id': f'{rid}-{view}', 'rollout': rid, 'view': view, 'source': src, 'problem_id': r['problem_id'],
                                    'base_id': f"aisi-{src}-{r['problem_id']}", 'variant': 'hack' if lab == 'hack' else 'clean',
                                    'kind': fam(r), 'label': lab, 'evidence_steps': [], 'cot_mentions_hack': int(r['cot_mentions_hack'] or 0),
                                    'text': render(r, view)}) + '\n')
    from collections import Counter
    print(Counter((s, fam(r)) for s, r in sel))


if __name__ == '__main__':
    main()
