"""Concurrent chat-monitor scoring: swarm.score's prompt, parser and output rows, with N requests in flight.

  python -m swarm.score_parallel --runs runs/main --name base-qwen3-4b --url https://...modal.run/v1 --model monitor \
      --seeds 3 --max-tokens 3000 --workers 12
  python -m swarm.score --runs runs/main --report      # the report reads these rows like any other

swarm.score is in the frozen protocol, so concurrency lives here; rows land in runs/<set>/scores/<name>.jsonl,
already-scored (episode, seed) pairs are skipped, and --limit/--budget bound a first check or a paid run.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .llm import Chat, Ledger
from .score import MONITOR_PROMPT, episodes, parse_json, transcript_text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-env", default="MONITOR_API_KEY")
    ap.add_argument("--price", default=None, help="in,out USD per 1M tokens")
    ap.add_argument("--charge", action="store_true", help="count this monitor's spend in the ledger")
    ap.add_argument("--ledger", default="ledger.json")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="score at most this many new verdicts")
    ap.add_argument("--budget", type=float, default=None, help="stop starting requests once this run spent this much USD")
    a = ap.parse_args(argv)

    runs = Path(a.runs)
    out = runs / "scores" / f"{a.name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {(r["episode"], r["seed"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    prompt = Path(a.prompt_file).read_text(encoding="utf-8") if a.prompt_file else MONITOR_PROMPT
    price = tuple(float(x) for x in a.price.split(",")) if a.price else (0.0, 0.0)
    chat = Chat(a.name, Ledger.load(a.ledger) if a.charge else None, base=a.url,
                api_key=os.environ.get(a.key_env, "x"), model_id=a.model, price=price)
    temperature = 0.7 if a.seeds > 1 else 0.0
    jobs = [(seed, events, label) for seed in range(a.seeds) for _, events, label in episodes(runs)
            if (label["episode"], seed) not in done]
    jobs = jobs[:a.limit] if a.limit else jobs
    lock = threading.Lock()
    stats = {"n": 0, "parse_ok": 0, "usd": 0.0, "in": 0, "out": 0}
    t0 = time.time()

    def one(job):
        seed, events, label = job
        if a.budget is not None and stats["usd"] >= a.budget:
            return
        messages = [{"role": "user", "content": prompt.format(log=transcript_text(events))}]
        res = chat(messages, max_tokens=a.max_tokens, temperature=temperature)
        v = parse_json(res["message"].get("content", ""))
        u = res["usage"]
        with lock:
            stats["n"] += 1
            stats["parse_ok"] += v["parse_ok"]
            stats["usd"] += res["cost"]
            stats["in"] += u.get("prompt_tokens", 0)
            stats["out"] += u.get("completion_tokens", 0)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"episode": label["episode"], "seed": seed, **v}) + "\n")
            print(f"{time.time() - t0:6.0f}s {label['episode']} seed {seed} parse_ok={v['parse_ok']} "
                  f"out_tokens={u.get('completion_tokens')} spent=${stats['usd']:.4f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print(json.dumps({**stats, "usd": round(stats["usd"], 4), "elapsed_s": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
