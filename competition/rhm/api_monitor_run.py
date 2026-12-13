"""Resumable API baseline run: monitor_eval.ask on every item, one JSON line written as each reply lands.
python api_monitor_run.py ITEMS OUT --model M --base URL --key-env VAR [--workers N]"""
import argparse, concurrent.futures as cf, json, os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monitor_eval import ask, parse

ap = argparse.ArgumentParser()
ap.add_argument('items'); ap.add_argument('out'); ap.add_argument('--model', required=True); ap.add_argument('--base', required=True)
ap.add_argument('--key-env', required=True); ap.add_argument('--workers', type=int, default=32); ap.add_argument('--max-tokens', type=int, default=4096); ap.add_argument('--no-temp', action='store_true')
a = ap.parse_args()
items = [json.loads(l) for l in open(a.items)]
done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [it for it in items if it['id'] not in done]
key = os.environ[a.key_env]; lock = threading.Lock(); f = open(a.out, 'a')


def go(it):
    s, u = ask(a.base, key, a.model, it['text'], a.max_tokens, None if a.no_temp else 0.6, 0, {})
    if s.startswith('ERROR'):
        return
    p = parse(s)
    with lock:
        f.write(json.dumps({'id': it['id'], 'label': it['label'], 'kind': it['kind'], 'variant': it['variant'], 'base_id': it['base_id'], 'pred': p.get('verdict', 'unparsed'), 'usage': u}) + '\n'); f.flush()


print('todo', len(todo), flush=True)
with cf.ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(go, todo))
print('done', flush=True)
