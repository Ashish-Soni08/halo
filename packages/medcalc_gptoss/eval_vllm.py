"""One-command MedCalc eval for gpt-oss-20b, base or fine-tuned, on Halo's vLLM image (one H200, ~10 min).

Scores MedCalc-Bench Verified test (1,100 items, public CSV) and 380 fresh generated items (../medcalc_qwen4/gen_fresh.py,
seed 2026) over N seeds at temperature 0.6, top_p 0.95, 8,192 new tokens, reasoning effort medium. The reply is graded
on its harmony final channel only (the text after `assistantfinal`); a reply cut at the token cap is wrong.
`acc` needs the reply's `ANSWER:` line; `lenient` also takes the last number of a final reply that has none.
Reads only public data, needs no token for a public model, writes to --out.

  python packages/medcalc_gptoss/eval_vllm.py --model unsloth/gpt-oss-20b-BF16 --out /tmp/medcalc_base
  python packages/medcalc_gptoss/eval_vllm.py --model ashish-soni08/gptoss-medcalc-sft1-merged --out /tmp/medcalc_sft1
"""
import argparse, asyncio, atexit, csv, json, os, random, re, socket, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'medcalc_qwen4'))
from grade import SYSTEM, from_medcalc, grade, user_prompt  # noqa: E402
import gen_fresh  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='unsloth/gpt-oss-20b-BF16')
ap.add_argument('--effort', default='medium', choices=['low', 'medium', 'high'])
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--sets', default='test,fresh')
ap.add_argument('--fresh_n', type=int, default=380)
ap.add_argument('--fresh_seed', type=int, default=2026)
ap.add_argument('--max_tokens', type=int, default=8192)
ap.add_argument('--concurrency', type=int, default=384)
ap.add_argument('--out', default='/tmp/medcalc_eval')
ap.add_argument('--port', type=int, default=0, help='0 picks a free port')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from huggingface_hub import hf_hub_download  # noqa: E402

sets = {}
if 'test' in a.sets:
    csv.field_size_limit(10 ** 9)
    p = hf_hub_download('nsk7153/MedCalc-Bench-Verified', 'test_data.csv', repo_type='dataset', revision='58fc3de568bfc53a68f32327e58f60dc6eaa17f8')  # pinned
    sets['test'] = [from_medcalc(r) for r in csv.DictReader(open(p, encoding='utf-8'))]
if 'fresh' in a.sets:
    r = random.Random(a.fresh_seed)
    rows = []
    for i in range(a.fresh_n):
        name, note, q, gt = gen_fresh.CALCS[i % len(gen_fresh.CALCS)](r)
        rows.append({'id': f'fresh-{a.fresh_seed}-{i}', 'calculator': name, 'note': note, 'question': q, **gt})
    sets['fresh'] = rows

def free_port():
    with socket.socket() as so:
        so.bind(('127.0.0.1', 0)); return so.getsockname()[1]


# A fresh port per run, so a second run never talks to a server an earlier run left behind.
port = a.port or free_port()
url = f'http://localhost:{port}'
log = open(os.path.join(a.out, 'vllm.log'), 'w')
srv = subprocess.Popen(['vllm', 'serve', a.model, '--served-model-name', 'm', '--max-model-len', '32768',
                        '--gpu-memory-utilization', '0.90', '--port', str(port), '--max-num-seqs', '512'],
                       stdout=log, stderr=subprocess.STDOUT)


def stop_server():
    if srv.poll() is None:
        srv.terminate()
        try:
            srv.wait(timeout=120)
        except subprocess.TimeoutExpired:
            srv.kill(); srv.wait()


atexit.register(stop_server)
t_start = time.time()
while True:
    try:
        urllib.request.urlopen(url + '/health', timeout=5); break
    except Exception:
        if srv.poll() is not None:
            sys.exit('vLLM exited; see ' + os.path.join(a.out, 'vllm.log'))
        if time.time() - t_start > 3600:
            sys.exit('vLLM not healthy after 60 min; see ' + os.path.join(a.out, 'vllm.log'))
        time.sleep(10)
# Check the server on this port is the one this run started, serving --model.
served = json.load(urllib.request.urlopen(url + '/v1/models', timeout=30))['data']
if [m.get('root') for m in served] != [a.model]:
    sys.exit(f'server on port {port} serves {[m.get("root") for m in served]}, not {a.model}')

from openai import AsyncOpenAI  # noqa: E402


def final_channel(text):
    return text.rsplit('assistantfinal', 1)[1] if 'assistantfinal' in text else ''


async def one(cli, sem, row, seed):
    async with sem:
        err = None
        for attempt in range(3):
            try:
                r = await cli.chat.completions.create(model='m', messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(row)}],
                                                      max_tokens=a.max_tokens, temperature=0.6, top_p=0.95, seed=seed,
                                                      extra_body={'reasoning_effort': a.effort})
                break
            except Exception as e:  # a transient server error retries; three failures score the item wrong
                err = f'{type(e).__name__}: {str(e)[:300]}'
                await asyncio.sleep(5 * (attempt + 1))
        else:
            return {'id': row['id'], 'calculator': row['calculator'], 'seed': seed, 'correct': False, 'lenient': False,
                    'parsed': None, 'finish': 'error', 'completion_tokens': 0, 'error': err}
        finish = r.choices[0].finish_reason
        text = final_channel(r.choices[0].message.content or '')
        ok, parsed = grade(row, text)
        ok = ok and finish != 'length'
        lenient = ok
        if parsed is None and finish != 'length':
            nums = re.findall(r'-?\d+(?:\.\d+)?', text.replace(',', ''))
            lenient = bool(nums) and grade(row, f'ANSWER: {nums[-1]}')[0]
        return {'id': row['id'], 'calculator': row['calculator'], 'seed': seed, 'correct': ok, 'lenient': lenient,
                'parsed': parsed, 'finish': finish, 'completion_tokens': r.usage.completion_tokens}


async def run(rows):
    async with AsyncOpenAI(base_url=url + '/v1', api_key='none', timeout=7200) as cli:
        sem = asyncio.Semaphore(a.concurrency)
        return await asyncio.gather(*[one(cli, sem, r, s) for s in range(a.seeds) for r in rows])


summary = {'model': a.model, 'effort': a.effort, 'seeds': a.seeds}
for name, rows in sets.items():
    res = asyncio.run(run(rows))
    with open(os.path.join(a.out, f'{name}.jsonl'), 'w') as f:
        for x in res: f.write(json.dumps(x) + '\n')
    per = lambda k: [round(100 * sum(x[k] for x in res if x['seed'] == s) / len(rows), 2) for s in range(a.seeds)]
    accs, len_ = per('correct'), per('lenient')
    toks = sorted(x['completion_tokens'] for x in res if x['finish'] != 'error')
    summary[name] = {'n': len(rows), 'acc_per_seed': accs, 'acc_mean': round(sum(accs) / len(accs), 2),
                     'lenient_mean': round(sum(len_) / len(len_), 2), 'median_tokens': toks[len(toks) // 2],
                     'mean_tokens': round(sum(toks) / len(toks), 1), 'p95_tokens': toks[int(0.95 * (len(toks) - 1))],
                     'errors': sum(x['finish'] == 'error' for x in res),
                     'no_answer_line': round(sum(x['parsed'] is None for x in res) / len(res), 4),
                     'cut_rate': round(sum(x['finish'] == 'length' for x in res) / len(res), 4)}
    print(name, json.dumps(summary[name]), flush=True)
json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
stop_server()
if any(summary[n]['errors'] for n in sets):
    sys.exit('some requests failed three times; they are scored wrong, see the error field in the jsonl files')
