"""HF Job: serve Qwen4-35B-A3B (base or merged adapter) with Halo's vLLM image and generate replies
for JSONL files of {id, task, messages, meta}. Grading happens offline. Uploads to runs/<tag>/."""
import argparse, asyncio, json, os, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--model_dir', default='/tmp/release'); ap.add_argument('--hf_model', default='Qwen/Qwen4-35B-A3B')
ap.add_argument('--work_repo', default='ashish-soni08/medcalc-qwen4-work'); ap.add_argument('--tag', required=True)
ap.add_argument('--inputs', nargs='+', required=True); ap.add_argument('--seeds', type=int, default=1)
ap.add_argument('--temperature', type=float, default=0.6); ap.add_argument('--max_tokens', type=int, default=6144)
ap.add_argument('--concurrency', type=int, default=256); ap.add_argument('--adapter', default='')
a = ap.parse_args()
from huggingface_hub import snapshot_download, HfApi
api = HfApi(); wd = '/tmp/work'; os.makedirs(wd, exist_ok=True)
snapshot_download(a.work_repo, repo_type='dataset', local_dir=wd, allow_patterns=['code/*'] + a.inputs)
if not os.path.exists(a.model_dir + '/config.json'):
    snapshot_download(a.hf_model, local_dir=a.model_dir)
if a.adapter:
    snapshot_download(a.work_repo, repo_type='dataset', local_dir=wd, allow_patterns=[a.adapter + '/adapter_*'])
    subprocess.run([sys.executable, f'{wd}/code/merge_lora.py', a.model_dir, f'{wd}/{a.adapter}', '/tmp/merged'], check=True)
    a.model_dir = '/tmp/merged'
srv = subprocess.Popen(['vllm', 'serve', a.model_dir, '--served-model-name', 'm', '--tokenizer', a.model_dir + '/tokenizer-compat',
                        '--max-model-len', '12288', '--gpu-memory-utilization', '0.90', '--limit-mm-per-prompt', '{"image":0,"video":0}',
                        '--moe-backend', 'triton', '--reasoning-parser', 'qwen3', '--port', '8000', '--max-num-seqs', '256'],
                       stdout=open('/tmp/vllm.log', 'w'), stderr=subprocess.STDOUT)
t0 = time.time()
while True:
    try: urllib.request.urlopen('http://localhost:8000/health', timeout=5); break
    except Exception:
        if srv.poll() is not None: print(open('/tmp/vllm.log').read()[-5000:]); sys.exit(1)
        time.sleep(10)
print('server ready s', time.time() - t0, flush=True)
from openai import AsyncOpenAI
cli = AsyncOpenAI(base_url='http://localhost:8000/v1', api_key='x', timeout=3600)
async def one(sem, row, seed):
    async with sem:
        try:
            r = await cli.chat.completions.create(model='m', messages=row['messages'], max_tokens=a.max_tokens, temperature=a.temperature, top_p=0.95, seed=seed)
            msg = r.choices[0].message
            return {'id': row['id'], 'task': row['task'], 'seed': seed, 'finish': r.choices[0].finish_reason, 'completion_tokens': r.usage.completion_tokens,
                    'content': msg.content or '', 'reasoning': getattr(msg, 'reasoning_content', None) or getattr(msg, 'reasoning', None) or ''}
        except Exception as e:
            return {'id': row['id'], 'task': row['task'], 'seed': seed, 'error': str(e)[:300], 'completion_tokens': 0, 'content': ''}
async def run(rows, out):
    sem = asyncio.Semaphore(a.concurrency); t = time.time()
    res = await asyncio.gather(*[one(sem, r, s) for s in range(a.seeds) for r in rows])
    toks = sum(x['completion_tokens'] for x in res)
    print(f'{out}: {len(res)} replies, {toks} tokens, {time.time()-t:.0f}s, {toks/(time.time()-t):.0f} tok/s', flush=True)
    with open(f'{wd}/{out}', 'w') as f:
        for x in res: f.write(json.dumps(x) + '\n')
    api.upload_file(path_or_fileobj=f'{wd}/{out}', path_in_repo=f'runs/{a.tag}/{out}', repo_id=a.work_repo, repo_type='dataset')
for inp in a.inputs:
    rows = [json.loads(l) for l in open(f'{wd}/{inp}')]
    asyncio.run(run(rows, f'gen_{os.path.basename(inp)}'))
api.upload_file(path_or_fileobj='/tmp/vllm.log', path_in_repo=f'runs/{a.tag}/vllm.log', repo_id=a.work_repo, repo_type='dataset')
print('done', flush=True)
