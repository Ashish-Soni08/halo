"""HF Job: serve gpt-oss-20b with vLLM and sample replies for MedCalc / SQL / ScriptDiff prompt files."""
import asyncio, json, os, subprocess, sys, time, urllib.request
EFFORT = os.environ['EFFORT']; TAG = os.environ['TAG']; REPO = 'ashish-soni08/gptoss-bakeoff-work'
from huggingface_hub import snapshot_download, HfApi
api = HfApi(); wd = '/tmp/work'
snapshot_download(REPO, repo_type='dataset', local_dir=wd, allow_patterns=['inputs/*'])
MODEL = os.environ.get('MODEL', 'openai/gpt-oss-20b')
srv = subprocess.Popen(['vllm', 'serve', MODEL, '--served-model-name', 'm', '--max-model-len', '32768',
                        '--gpu-memory-utilization', '0.90', '--port', '8000', '--max-num-seqs', '512', '--async-scheduling'],
                       stdout=open('/tmp/vllm.log', 'w'), stderr=subprocess.STDOUT)
t0 = time.time()
while True:
    try: urllib.request.urlopen('http://localhost:8000/health', timeout=5); break
    except Exception:
        if srv.poll() is not None: print(open('/tmp/vllm.log').read()[-6000:]); sys.exit(1)
        time.sleep(10)
print('server ready s', round(time.time() - t0), flush=True)
from openai import AsyncOpenAI
cli = AsyncOpenAI(base_url='http://localhost:8000/v1', api_key='x', timeout=7200)
# (file, runs) where a run is (label, temperature, top_p, n, max_tokens, seed)
PLAN = {
  'medcalc': [(f's{s}', 0.6, 0.95, 1, 8192, s) for s in range(3)],
  'scriptdiff': [(f's{s}', 0.6, 0.95, 1, 6144, s) for s in range(3)],
  'fresh': [(f's{s}', 0.6, 0.95, 1, 8192, s) for s in range(3)],
  'general': [('s0', 0.6, 0.95, 1, 8192, 0)],
  'sql': [('greedy', 0.0, 1.0, 1, 4096, 0)] + [(f's{s}', 0.8, 0.95, 8, 4096, s) for s in range(3)],
}
only = os.environ['ONLY'].split(',')
async def one(sem, row, run):
    label, t, p, n, mx, seed = run
    async with sem:
        for attempt in range(3):
            try:
                r = await cli.chat.completions.create(model='m', messages=row['messages'], max_tokens=mx, temperature=t, top_p=p,
                                                      n=n, seed=seed, extra_body={'reasoning_effort': EFFORT})
                outs = []
                for c in r.choices:
                    m = c.message
                    rs = getattr(m, 'reasoning_content', None) or getattr(m, 'reasoning', None) or ''
                    outs.append({'content': m.content or '', 'finish': c.finish_reason, 'reasoning_chars': len(rs), 'reasoning': rs[:4000]})
                return {'id': row['id'], 'run': label, 'completion_tokens': r.usage.completion_tokens, 'outs': outs}
            except Exception as e:
                err = str(e)[:300]; await asyncio.sleep(5)
        return {'id': row['id'], 'run': label, 'error': err, 'completion_tokens': 0, 'outs': []}
async def go(name):
    rows = [json.loads(l) for l in open(f'{wd}/inputs/{name}.jsonl')]
    sem = asyncio.Semaphore(384); t = time.time()
    res = await asyncio.gather(*[one(sem, r, run) for run in PLAN[name] for r in rows])
    toks = sum(x['completion_tokens'] for x in res); errs = sum('error' in x for x in res)
    print(f'{name}: {len(res)} requests, {errs} errors, {toks} tokens, {time.time()-t:.0f}s, {toks/(time.time()-t):.0f} tok/s', flush=True)
    path = f'/tmp/{name}.jsonl'
    with open(path, 'w') as f:
        for x in res: f.write(json.dumps(x) + '\n')
    api.upload_file(path_or_fileobj=path, path_in_repo=f'runs/{TAG}/{name}.jsonl', repo_id=REPO, repo_type='dataset')
for name in only:
    asyncio.run(go(name))
api.upload_file(path_or_fileobj='/tmp/vllm.log', path_in_repo=f'runs/{TAG}/vllm.log', repo_id=REPO, repo_type='dataset')
print('done', round(time.time() - t0), flush=True)
