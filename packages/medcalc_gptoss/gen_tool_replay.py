"""Tool-call self-replay rows for the MedCalc gpt-oss mix: gpt-oss-20b's own correct function calls.

MedCalc training made the model answer offered-function questions itself (BFCL simple 83.0 -> 74.0). These rows put
calling back in the mix. Prompts and tool declarations come from Salesforce/xlam-function-calling-60k (CC-BY-4.0;
generated with DeepSeek and Mixtral models, no OpenAI/Meta/Anthropic outputs), single-call items only, none sharing a
13-word run with the BFCL check sets. gpt-oss-20b (the BF16 training base) answers each prompt with the tools rendered
by its chat template (reasoning medium, temperature 0.6); a row is kept only when its one call matches xLAM's answer
(same function, same arguments). The row stores the model's own analysis text and call, and the tools as a JSON string
for the SFT config's tools_field. Runs on Halo's vLLM image, one H200:

  python packages/medcalc_gptoss/gen_tool_replay.py --n_try 1600 --keep 400 --out tool_replay.jsonl
"""
import argparse, asyncio, atexit, json, os, random, re, socket, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='unsloth/gpt-oss-20b-BF16')
ap.add_argument('--n_try', type=int, default=1600)
ap.add_argument('--keep', type=int, default=400)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()

from huggingface_hub import hf_hub_download  # noqa: E402

words = lambda s: re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split()
BASIC = {'str': 'string', 'int': 'integer', 'float': 'number', 'bool': 'boolean', 'dict': 'object', 'list': 'array',
         'set': 'array', 'tuple': 'array'}


def jtype(t):
    t = t.split(',')[0].strip()
    head = t.split('[')[0].strip().lower()
    return BASIC.get(head, 'string')


def to_schema(tool):
    props, req = {}, []
    for k, v in tool['parameters'].items():
        props[k] = {'type': jtype(v.get('type', 'str')), 'description': v.get('description', '')}
        if 'optional' not in v.get('type', ''):
            req.append(k)
    return {'type': 'function', 'function': {'name': tool['name'], 'description': tool.get('description', ''),
                                             'parameters': {'type': 'object', 'properties': props, 'required': req}}}


def bfcl_grams():
    g = set()
    for name in ('simple', 'live_simple'):
        for l in open(hf_hub_download('gorilla-llm/Berkeley-Function-Calling-Leaderboard', f'BFCL_v3_{name}.json', repo_type='dataset', revision='61fc0608cfd831fcfbbaa676ebdfef0ed963eeda')):
            w = words(json.loads(l)['question'][0][0]['content'])
            g.update(' '.join(w[j:j + 13]) for j in range(len(w) - 12))
    return g


def same(v, ok):
    if isinstance(ok, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool):
        return abs(v - ok) < 1e-6
    if isinstance(ok, str) and isinstance(v, str):
        return v.strip() == ok.strip()
    if isinstance(ok, list) and isinstance(v, list):
        return len(v) == len(ok) and all(same(x, y) for x, y in zip(v, ok))
    if isinstance(ok, dict) and isinstance(v, dict):
        return set(v) == set(ok) and all(same(v[k], ok[k]) for k in ok)
    return v == ok


items = json.load(open(hf_hub_download('Salesforce/xlam-function-calling-60k', 'xlam_function_calling_60k.json', repo_type='dataset', revision='26d14ebfe18b1f7b524bd39b404b50af5dc97866'), encoding='utf-8'))
grams = bfcl_grams()
pool = []
for x in items:
    ans = json.loads(x['answers'])
    if len(ans) != 1:
        continue
    w = words(x['query'])
    if any(' '.join(w[j:j + 13]) in grams for j in range(len(w) - 12)):
        continue
    pool.append(x)
random.Random(a.seed).shuffle(pool)
pool = pool[:a.n_try]
print('single-call items', len(pool), flush=True)


def free_port():
    with socket.socket() as so:
        so.bind(('127.0.0.1', 0)); return so.getsockname()[1]


port = free_port(); url = f'http://localhost:{port}'
srv = subprocess.Popen(['vllm', 'serve', a.model, '--served-model-name', 'm', '--max-model-len', '32768', '--port', str(port),
                        '--gpu-memory-utilization', '0.90', '--max-num-seqs', '256'],
                       stdout=open(a.out + '.vllm.log', 'w'), stderr=subprocess.STDOUT)
atexit.register(lambda: srv.poll() is None and (srv.terminate(), srv.wait(timeout=120)))
t0 = time.time()
while True:
    try: urllib.request.urlopen(url + '/health', timeout=5); break
    except Exception:
        if srv.poll() is not None or time.time() - t0 > 3600: sys.exit('vLLM did not come up')
        time.sleep(10)

from openai import AsyncOpenAI  # noqa: E402

CALL = re.compile(r'to=functions\.([\w.\-]+)[^{]*?<\|message\|>')
ANALYSIS = re.compile(r'<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>', re.S)


async def one(cli, sem, x):
    tools = [to_schema(t) for t in json.loads(x['tools'])]
    async with sem:
        try:
            r = await cli.chat.completions.create(model='m', messages=[{'role': 'user', 'content': x['query']}], tools=tools,
                                                  tool_choice='none', max_tokens=4096, temperature=0.6, top_p=0.95, seed=a.seed,
                                                  extra_body={'reasoning_effort': 'medium', 'skip_special_tokens': False})
        except Exception as e:
            return None
    text = r.choices[0].message.content or ''
    calls = list(CALL.finditer(text))
    an = ANALYSIS.search(text)
    if len(calls) != 1 or not an:
        return None
    try:
        args, _ = json.JSONDecoder().raw_decode(text[calls[0].end():].lstrip())
    except json.JSONDecodeError:
        return None
    want = json.loads(x['answers'])[0]
    if calls[0].group(1) != want['name'] or not same(args, want['arguments']):
        return None
    return {'messages': [{'role': 'user', 'content': x['query']},
                         {'role': 'assistant', 'content': an.group(1).strip(),
                          'tool_calls': [{'type': 'function', 'function': {'name': want['name'], 'arguments': json.dumps(args)}}]}],
            'tools': json.dumps(tools), 'source': 'replay-oss-tools', 'id': f"xlam-{x['id']}"}


async def run():
    async with AsyncOpenAI(base_url=url + '/v1', api_key='none', timeout=3600) as cli:
        sem = asyncio.Semaphore(256)
        return await asyncio.gather(*[one(cli, sem, x) for x in pool])


res = [r for r in asyncio.run(run()) if r]
print(f'kept {len(res)} of {len(pool)} ({100 * len(res) / len(pool):.1f}% matched xLAM)', flush=True)
with open(a.out, 'w', encoding='utf-8') as f:
    for r in res[:a.keep]:
        f.write(json.dumps(r) + '\n')
