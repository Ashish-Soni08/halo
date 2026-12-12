"""One-command MedCalc eval for Qwen4-35B-A3B, base or with a LoRA adapter, on Halo's vLLM image.

Scores MedCalc-Bench Verified test (1,100 items, public CSV) and fresh generated items (gen_fresh.py) over N seeds
at temperature 0.6, top_p 0.95, 6,144 new tokens. An adapter is folded into the release with merge_lora.py first,
because the image's vLLM serves Qwen4 only as the full composite release.

  python packages/medcalc_qwen4/eval_vllm.py --out /tmp/medcalc_eval                       # base model
  python packages/medcalc_qwen4/eval_vllm.py --adapter <hf adapter repo> --out /tmp/medcalc_eval_lora
"""
import argparse, asyncio, csv, json, os, random, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grade import SYSTEM, from_medcalc, grade, user_prompt  # noqa: E402
import gen_fresh  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='Qwen/Qwen4-35B-A3B')
ap.add_argument('--adapter', default='', help='HF repo id or local folder with adapter_model.safetensors')
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--sets', default='test,fresh')
ap.add_argument('--fresh_n', type=int, default=380)
ap.add_argument('--fresh_seed', type=int, default=2026)
ap.add_argument('--max_tokens', type=int, default=6144)
ap.add_argument('--concurrency', type=int, default=256)
ap.add_argument('--out', default='/tmp/medcalc_eval')
ap.add_argument('--work', default='/tmp/medcalc_work', help='scratch for the release and the merged copy')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

model_dir = snapshot_download(a.model, local_dir=os.path.join(a.work, 'release'))
if a.adapter:
    ad = a.adapter if os.path.isdir(a.adapter) else snapshot_download(a.adapter, local_dir=os.path.join(a.work, 'adapter'), allow_patterns=['adapter_*'])
    merged = os.path.join(a.work, 'merged')
    subprocess.run([sys.executable, os.path.join(HERE, 'merge_lora.py'), model_dir, ad, merged], check=True)
    model_dir = merged

sets = {}
if 'test' in a.sets:
    csv.field_size_limit(10 ** 9)
    p = hf_hub_download('nsk7153/MedCalc-Bench-Verified', 'test_data.csv', repo_type='dataset')
    sets['test'] = [from_medcalc(r) for r in csv.DictReader(open(p, encoding='utf-8'))]
if 'fresh' in a.sets:
    r = random.Random(a.fresh_seed)
    rows = []
    for i in range(a.fresh_n):
        name, note, q, gt = gen_fresh.CALCS[i % len(gen_fresh.CALCS)](r)
        rows.append({'id': f'fresh-{a.fresh_seed}-{i}', 'calculator': name, 'note': note, 'question': q, **gt})
    sets['fresh'] = rows

log = open(os.path.join(a.out, 'vllm.log'), 'w')
srv = subprocess.Popen(['vllm', 'serve', model_dir, '--served-model-name', 'm', '--tokenizer', os.path.join(model_dir, 'tokenizer-compat'),
                        '--max-model-len', '10240', '--gpu-memory-utilization', '0.90', '--limit-mm-per-prompt', '{"image":0,"video":0}',
                        '--moe-backend', 'triton', '--reasoning-parser', 'qwen3', '--port', '8000', '--max-num-seqs', '256'],
                       stdout=log, stderr=subprocess.STDOUT)
while True:
    try:
        urllib.request.urlopen('http://localhost:8000/health', timeout=5); break
    except Exception:
        if srv.poll() is not None:
            sys.exit('vLLM exited; see ' + os.path.join(a.out, 'vllm.log'))
        time.sleep(10)

from openai import AsyncOpenAI  # noqa: E402
cli = AsyncOpenAI(base_url='http://localhost:8000/v1', api_key='none', timeout=3600)


async def one(sem, row, seed):
    async with sem:
        r = await cli.chat.completions.create(model='m', messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(row)}],
                                              max_tokens=a.max_tokens, temperature=0.6, top_p=0.95, seed=seed)
        text = r.choices[0].message.content or ''
        ok, parsed = grade(row, text)
        return {'id': row['id'], 'calculator': row['calculator'], 'seed': seed, 'correct': ok, 'parsed': parsed,
                'finish': r.choices[0].finish_reason, 'completion_tokens': r.usage.completion_tokens}


async def run(rows):
    sem = asyncio.Semaphore(a.concurrency)
    return await asyncio.gather(*[one(sem, r, s) for s in range(a.seeds) for r in rows])


summary = {'model': a.model, 'adapter': a.adapter, 'seeds': a.seeds}
for name, rows in sets.items():
    res = asyncio.run(run(rows))
    with open(os.path.join(a.out, f'{name}.jsonl'), 'w') as f:
        for x in res: f.write(json.dumps(x) + '\n')
    accs = [sum(x['correct'] for x in res if x['seed'] == s) / len(rows) for s in range(a.seeds)]
    toks = sorted(x['completion_tokens'] for x in res)
    summary[name] = {'n': len(rows), 'acc_per_seed': accs, 'acc_mean': sum(accs) / len(accs), 'median_tokens': toks[len(toks) // 2],
                     'cut_rate': sum(x['finish'] == 'length' for x in res) / len(res)}
    print(name, json.dumps(summary[name]), flush=True)
json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
srv.terminate()
