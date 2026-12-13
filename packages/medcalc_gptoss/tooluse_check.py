"""Tool-use check: does MedCalc training keep gpt-oss-20b's function calling? Base vs trained, same serving setup.

Scores the Berkeley Function-Calling Leaderboard v3 `simple` (400) and `live_simple` (258) sets: one user turn, one
or a few offered functions, one expected call. The functions go in as OpenAI tools, which the model's chat template
renders as gpt-oss's `functions` namespace (reasoning medium, temperature 0.6, seed 0). Halo's vLLM image serves gpt-oss
through its chat template rather than vLLM's Harmony renderer, and vLLM's gpt-oss tool parser is a stub there, so the
check asks with tool_choice none, keeps special tokens, and reads the call from the raw harmony text
(`to=functions.NAME ... <|message|>{json}`). A reply passes when it
makes exactly one call, to the expected function, with every required argument at one of the accepted values and no
argument the answer key does not know. This is BFCL's AST check in short form, not its official scorer.

  python packages/medcalc_gptoss/tooluse_check.py --model unsloth/gpt-oss-20b-BF16 --out /tmp/tool_base
"""
import argparse, asyncio, atexit, json, os, re, socket, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--sets', default='simple,live_simple')
ap.add_argument('--effort', default='medium')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from huggingface_hub import hf_hub_download  # noqa: E402

REPO = 'gorilla-llm/Berkeley-Function-Calling-Leaderboard'
REV = '61fc0608cfd831fcfbbaa676ebdfef0ed963eeda'  # pinned dataset commit
TYPES = {'dict': 'object', 'float': 'number', 'tuple': 'array', 'list': 'array', 'any': 'string'}


def schema(s):
    if isinstance(s, dict):
        s = {k: schema(v) for k, v in s.items()}
        if isinstance(s.get('type'), str):
            s['type'] = TYPES.get(s['type'], s['type'])
    elif isinstance(s, list):
        s = [schema(v) for v in s]
    return s


def load(name):
    q = [json.loads(l) for l in open(hf_hub_download(REPO, f'BFCL_v3_{name}.json', repo_type='dataset', revision=REV))]
    ans = {json.loads(l)['id']: json.loads(l)['ground_truth'] for l in open(hf_hub_download(REPO, f'possible_answer/BFCL_v3_{name}.json', repo_type='dataset', revision=REV))}
    return [{**x, 'answer': ans[x['id']]} for x in q]


def same(v, ok):
    if isinstance(ok, str) and isinstance(v, str):
        return v.strip().lower() == ok.strip().lower()
    if isinstance(ok, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool):
        return abs(v - ok) < 1e-6
    if isinstance(ok, list) and isinstance(v, list):
        return len(v) == len(ok) and all(same(x, y) for x, y in zip(v, ok))
    if isinstance(ok, dict) and isinstance(v, dict):
        return set(v) <= set(ok) and all(any(same(v[k], o) for o in ok[k]) if isinstance(ok[k], list) else same(v[k], ok[k]) for k in v)
    return v == ok


def passes(calls, gt):
    if len(calls) != 1:
        return False
    (fname, allowed), = gt[0].items()
    name, args = calls[0]
    if name != fname or not isinstance(args, dict) or set(args) - set(allowed):
        return False
    for k, oks in allowed.items():
        if k not in args:
            if '' not in oks:
                return False
        elif not any(same(args[k], o) for o in oks if o != ''):
            return False
    return True


def free_port():
    with socket.socket() as so:
        so.bind(('127.0.0.1', 0)); return so.getsockname()[1]


port = free_port(); url = f'http://localhost:{port}'
srv = subprocess.Popen(['vllm', 'serve', a.model, '--served-model-name', 'm', '--max-model-len', '32768', '--port', str(port),
                        '--gpu-memory-utilization', '0.90', '--max-num-seqs', '256'], stdout=open(os.path.join(a.out, 'vllm.log'), 'w'), stderr=subprocess.STDOUT)


def stop():
    if srv.poll() is None:
        srv.terminate()
        try: srv.wait(timeout=120)
        except subprocess.TimeoutExpired: srv.kill(); srv.wait()


atexit.register(stop)
t0 = time.time()
while True:
    try: urllib.request.urlopen(url + '/health', timeout=5); break
    except Exception:
        if srv.poll() is not None or time.time() - t0 > 3600: sys.exit('vLLM did not come up; see vllm.log')
        time.sleep(10)
served = [m.get('root') for m in json.load(urllib.request.urlopen(url + '/v1/models'))['data']]
if served != [a.model]: sys.exit(f'port {port} serves {served}, not {a.model}')

from openai import AsyncOpenAI  # noqa: E402

CALL = re.compile(r'to=functions\.([\w.\-]+)[^{]*?<\|message\|>')


async def one(cli, sem, x):
    tools = [{'type': 'function', 'function': {'name': f['name'], 'description': f.get('description', ''), 'parameters': schema(f['parameters'])}} for f in x['function']]
    async with sem:
        for attempt in range(3):
            try:
                r = await cli.chat.completions.create(model='m', messages=x['question'][0], tools=tools, tool_choice='none', max_tokens=4096,
                                                      temperature=0.6, top_p=0.95, seed=0, extra_body={'reasoning_effort': a.effort, 'skip_special_tokens': False})
                break
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:300]}'; await asyncio.sleep(5 * (attempt + 1))
        else:
            return {'id': x['id'], 'pass': False, 'error': err}
    text = r.choices[0].message.content or ''
    calls = []
    for mt in CALL.finditer(text):
        body = text[mt.end():]
        try: args, _ = json.JSONDecoder().raw_decode(body.lstrip())
        except json.JSONDecodeError: args = None
        calls.append((mt.group(1), args))
    return {'id': x['id'], 'pass': passes(calls, x['answer']), 'calls': calls, 'finish': r.choices[0].finish_reason, 'text': text[-600:],
            'completion_tokens': r.usage.completion_tokens}


async def run(rows):
    async with AsyncOpenAI(base_url=url + '/v1', api_key='none', timeout=3600) as cli:
        sem = asyncio.Semaphore(256)
        return await asyncio.gather(*[one(cli, sem, x) for x in rows])


summary = {'model': a.model, 'effort': a.effort}
for name in a.sets.split(','):
    res = asyncio.run(run(load(name)))
    with open(os.path.join(a.out, f'tool_{name}.jsonl'), 'w') as f:
        for x in res: f.write(json.dumps(x) + '\n')
    summary[name] = {'n': len(res), 'pass': round(100 * sum(x['pass'] for x in res) / len(res), 2),
                     'no_call': sum(not x.get('calls') for x in res), 'errors': sum('error' in x for x in res)}
    print(name, summary[name], flush=True)
json.dump(summary, open(os.path.join(a.out, 'tool_summary.json'), 'w'), indent=1)
stop()
