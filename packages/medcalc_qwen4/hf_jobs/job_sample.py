"""HF Job: serve Qwen4-35B-A3B (base or merged) with Halo's vLLM image, then
(1) eval: test (1,100) + fresh (380) x N seeds, (2) optional sampling of K replies per train row.
Writes JSONL results and uploads them to a private HF dataset repo."""
import argparse, asyncio, json, os, subprocess, sys, time, random


ap = argparse.ArgumentParser()
ap.add_argument('--model_dir', default='/tmp/release')
ap.add_argument('--hf_model', default='Qwen/Qwen4-35B-A3B')
ap.add_argument('--work_repo', default='ashish-soni08/medcalc-qwen4-work')
ap.add_argument('--tag', default='base')
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--temperature', type=float, default=0.6)
ap.add_argument('--sample_k', type=int, default=0)
ap.add_argument('--sample_limit', type=int, default=0)
ap.add_argument('--max_tokens', type=int, default=6144)
ap.add_argument('--concurrency', type=int, default=192)
ap.add_argument('--skip_test', action='store_true')
ap.add_argument('--adapter', default='')  # folder in the work repo, e.g. adapters/sft1
a = ap.parse_args()

from huggingface_hub import snapshot_download, HfApi
api = HfApi()
wd = '/tmp/work'; os.makedirs(wd, exist_ok=True)
snapshot_download(a.work_repo, repo_type='dataset', local_dir=wd, allow_patterns=['code/*', 'data/*'])
sys.path.insert(0, f'{wd}/code')
from grade import grade, from_medcalc, user_prompt, SYSTEM

if not os.path.exists(a.model_dir + '/config.json'):
    t = time.time(); snapshot_download(a.hf_model, local_dir=a.model_dir); print('download s', time.time() - t, flush=True)
if a.adapter:
    snapshot_download(a.work_repo, repo_type='dataset', local_dir=wd, allow_patterns=[a.adapter + '/adapter_*'])
    subprocess.run([sys.executable, f'{wd}/code/merge_lora.py', a.model_dir, f'{wd}/{a.adapter}', '/tmp/merged'], check=True)
    a.model_dir = '/tmp/merged'

srv = subprocess.Popen(['vllm', 'serve', a.model_dir, '--served-model-name', 'm', '--tokenizer', a.model_dir + '/tokenizer-compat',
                        '--max-model-len', '10240', '--gpu-memory-utilization', '0.90', '--limit-mm-per-prompt', '{"image":0,"video":0}',
                        '--moe-backend', 'triton', '--reasoning-parser', 'qwen3', '--port', '8000', '--max-num-seqs', '256'],
                       stdout=open('/tmp/vllm.log', 'w'), stderr=subprocess.STDOUT)
import urllib.request
t0 = time.time()
while True:
    try:
        urllib.request.urlopen('http://localhost:8000/health', timeout=5); break
    except Exception:
        if srv.poll() is not None:
            print(open('/tmp/vllm.log').read()[-5000:]); sys.exit(1)
        time.sleep(10)
print('server ready s', time.time() - t0, flush=True)

from openai import AsyncOpenAI
cli = AsyncOpenAI(base_url='http://localhost:8000/v1', api_key='x', timeout=3600)
sem = None

async def one(row, seed, temp):
    async with sem:
        try:
            r = await cli.chat.completions.create(model='m', messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(row)}],
                                                  max_tokens=a.max_tokens, temperature=temp, top_p=0.95, seed=seed)
            msg = r.choices[0].message; text = msg.content or ''
            reasoning = getattr(msg, 'reasoning_content', None) or getattr(msg, 'reasoning', None) or ''
            ok, parsed = grade(row, text)
            return {'id': row['id'], 'seed': seed, 'correct': ok, 'parsed': parsed, 'finish': r.choices[0].finish_reason,
                    'completion_tokens': r.usage.completion_tokens, 'content': text, 'reasoning': reasoning}
        except Exception as e:
            return {'id': row['id'], 'seed': seed, 'correct': False, 'parsed': None, 'error': str(e)[:300], 'completion_tokens': 0}

async def run(rows, seeds, temp, out):
    global sem
    sem = asyncio.Semaphore(a.concurrency)
    t = time.time()
    res = await asyncio.gather(*[one(r, s, temp) for s in seeds for r in rows])
    toks = sum(x['completion_tokens'] for x in res)
    print(f'{out}: {len(res)} replies, {toks} tokens, {time.time()-t:.0f}s, {toks/(time.time()-t):.0f} tok/s', flush=True)
    with open(f'{wd}/{out}', 'w') as f:
        for x in res: f.write(json.dumps(x) + '\n')
    return res

def summarize(res, name):
    by = {}
    for x in res: by.setdefault(x['seed'], []).append(x)
    accs = [sum(y['correct'] for y in v) / len(v) for v in by.values()]
    tok = sorted(x['completion_tokens'] for x in res)
    cut = sum(1 for x in res if x.get('finish') == 'length') / len(res)
    s = {'set': name, 'acc_per_seed': accs, 'acc_mean': sum(accs) / len(accs), 'median_tokens': tok[len(tok) // 2], 'mean_tokens': sum(tok) / len(tok), 'cut_rate': cut}
    print(json.dumps(s), flush=True); return s

test = [from_medcalc(r) for r in [json.loads(l) for l in open(f'{wd}/data/test.jsonl')]]
fresh = [json.loads(l) for l in open(f'{wd}/data/fresh_eval.jsonl')]
summ = []
if a.seeds and not a.skip_test:
    summ.append(summarize(asyncio.run(run(test, list(range(a.seeds)), a.temperature, f'eval_test_{a.tag}.jsonl')), 'test'))
if a.seeds:
    summ.append(summarize(asyncio.run(run(fresh, list(range(a.seeds)), a.temperature, f'eval_fresh_{a.tag}.jsonl')), 'fresh'))
if a.sample_k:
    tr = [json.loads(l) for l in open(f'{wd}/data/train_clean.jsonl')]
    rows = [from_medcalc(r) | {'id': f"train-{r['Row Number']}"} for r in tr]
    random.Random(0).shuffle(rows)
    if a.sample_limit: rows = rows[:a.sample_limit]
    res = asyncio.run(run(rows, list(range(100, 100 + a.sample_k)), 1.0, f'samples_{a.tag}.jsonl'))
    summ.append(summarize(res, 'train_samples'))
json.dump(summ, open(f'{wd}/summary_{a.tag}.json', 'w'))
for fn in os.listdir(wd):
    if fn.endswith('.jsonl') or fn.endswith('.json'):
        api.upload_file(path_or_fileobj=f'{wd}/{fn}', path_in_repo=f'runs/{a.tag}/{fn}', repo_id=a.work_repo, repo_type='dataset')
api.upload_file(path_or_fileobj='/tmp/vllm.log', path_in_repo=f'runs/{a.tag}/vllm.log', repo_id=a.work_repo, repo_type='dataset')
print('done', flush=True)
