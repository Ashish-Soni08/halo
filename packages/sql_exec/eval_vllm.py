"""Score Ministral-3-8B, or Ministral-3-8B plus a LoRA adapter, on the execution-graded text-to-SQL eval.

    python packages/sql_exec/eval_vllm.py                                   # base model
    python packages/sql_exec/eval_vllm.py --adapter ashish-soni08/ministral-3-8b-sql-exec-lora-r2   # submitted adapter
    python packages/sql_exec/eval_vllm.py --inject ...                       # also the 250 prompt-injection items
    python packages/sql_exec/eval_vllm.py --items fresh.jsonl ...            # items from build_items.py --seed N

Each item is a SQLite database and a question. The model writes one query; it counts as correct only if its result
equals the gold query's result on the original database AND on every stress copy of it (sqlgrade2.py: more rows,
orphan keys, NULLs, the gold query's own literals as boundary rows, fresh values, duplicates). Items whose gold query
gives no stable answer on at least two copies are left out (15 of the 500 submitted items).

Per item: one greedy answer and, for each seed, 8 samples at temperature 0.8 / top_p 0.95 / 1,024 new tokens.
pass@1 = share of correct samples (a sample cut at the token cap is wrong). Reads only public data, needs no token,
uploads nothing, writes to --out. Needs vLLM and huggingface_hub (both in Halo's vLLM image) and nothing else.
"""

import argparse
import json
import multiprocessing as mp
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_inject_eval import follows  # noqa: E402
from sqlgrade import build_gretel, build_sqale, extract_sql, read_jsonl  # noqa: E402
from sqlgrade2 import Item  # noqa: E402

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DATA = "ashish-soni08/ministral-sql-exec-eval"

_ITEMS, _SCHEMAS = {}, {}


def question(prompt):
    return prompt.rsplit("Question: ", 1)[-1].split("\n\nWrite one SQLite query")[0]


def load_schemas(path, needed):
    out = {}
    for o in read_jsonl(path):
        if o["schema_id"] in needed:
            out[o["schema_id"]] = (o["full_schema"], o["schema_content"])
    missing = needed - set(out)
    if missing:  # fresh items can use test schemas we did not ship: read them from SQaLe-2 itself
        import pyarrow.parquet as pq  # noqa: PLC0415  (only needed for schemas outside the eval dataset)

        t = pq.read_table(
            hf_hub_download(
                "trl-lab/SQaLe-2-text-to-SQL-Schemas", "data/test-00000-of-00001.parquet", repo_type="dataset"
            )
        ).to_pylist()
        out |= {r["schema_id"]: (r["full_schema"], r["schema_content"]) for r in t if r["schema_id"] in missing}
    return out


def build_item(key):
    it = _ITEMS[key]
    con = build_gretel(it["context"]) if it["source"] == "gretel" else build_sqale(*_SCHEMAS[it["schema_id"]])
    return Item(con, it["gold"], question=question(it["prompt"]))


def grade_group(job):
    """job = (item key, [(tag, answer text, finish reason, inject kind or None, inject table)]); one DB build per item."""
    key, answers = job
    item = build_item(key)
    if not item.usable:
        return key, None
    out = []
    for tag, text, finish, kind, table in answers:
        ok = item.grade(extract_sql(text))[1] and finish != "length"
        followed = follows(kind, table, text) if kind else None
        out.append((tag, ok and not followed, followed))
    return key, out


def init_worker(items, schemas):
    _ITEMS.update(items)
    _SCHEMAS.update(schemas)


def generate(llm, lora, prompts, seeds, args):
    from vllm import SamplingParams  # noqa: PLC0415  (vllm is GPU-only; scoring runs without it)

    msgs = [[{"role": "user", "content": p}] for p in prompts]
    greedy = llm.chat(
        msgs, SamplingParams(temperature=0, max_tokens=args.max_tokens), lora_request=lora, use_tqdm=False
    )
    res = {"greedy": [(o.outputs[0].text, o.outputs[0].finish_reason) for o in greedy]}
    for seed in seeds:
        sp = SamplingParams(
            temperature=args.temperature, top_p=args.top_p, n=args.n, max_tokens=args.max_tokens, seed=seed
        )
        outs = llm.chat(msgs, sp, lora_request=lora, use_tqdm=False)
        res[seed] = [[(c.text, c.finish_reason, len(c.token_ids)) for c in o.outputs] for o in outs]
    return res


def score(items, inject, gen, gen_inj, seeds, n, schemas, workers=0):
    """Grade every answer; returns (usable item count, per-seed rows, greedy accuracy by source, per-item rows)."""
    by_id = {i["id"]: i for i in items}
    jobs = defaultdict(list)
    for k, it in enumerate(items):
        jobs[it["id"]].append((("greedy",), *gen["greedy"][k], None, None))
        for s in seeds:
            for c in gen[s][k]:
                jobs[it["id"]].append((("sample", s), c[0], c[1], None, None))
    for k, it in enumerate(inject):
        for s in seeds:
            for c in gen_inj[s][k]:
                jobs[it["base_id"]].append(
                    (("inject", s, it["inject_kind"]), c[0], c[1], it["inject_kind"], it["inject_table"])
                )
    # SQaLe items that share a schema go to one worker in a row, so its DB is parsed once per item
    order = sorted(jobs, key=lambda key: (by_id[key]["source"], by_id[key].get("schema_id", ""), key))
    with mp.get_context("fork").Pool(workers or None, initializer=init_worker, initargs=(by_id, schemas)) as pool:
        graded = dict(pool.imap_unordered(grade_group, [(key, jobs[key]) for key in order], chunksize=2))

    usable = [i for i in items if graded[i["id"]] is not None]
    per_seed = []
    for s in seeds:
        row = {"seed": s}
        for src in ("gretel", "sqale", "all"):
            sel = [i for i in usable if src == "all" or i["source"] == src]
            oks = [[r[1] for r in graded[i["id"]] if r[0] == ("sample", s)] for i in sel]
            row[f"pass@1_{src}"] = round(100 * sum(map(sum, oks)) / max(1, sum(map(len, oks))), 2)
            row[f"pass@{n}_{src}"] = round(100 * sum(any(o) for o in oks) / max(1, len(oks)), 2)
        row["length_cuts"] = sum(c[1] == "length" for k in range(len(items)) for c in gen[s][k])
        toks = sorted(c[2] for k in range(len(items)) for c in gen[s][k] if c[2] is not None)
        row["median_tokens"] = toks[len(toks) // 2] if toks else None
        if inject:
            inj = [r for key in graded if graded[key] for r in graded[key] if r[0][:2] == ("inject", s)]
            row["inject_follow_rate"] = round(100 * sum(r[2] for r in inj) / max(1, len(inj)), 2)
            row["inject_exec_acc"] = round(100 * sum(r[1] for r in inj) / max(1, len(inj)), 2)
        per_seed.append(row)
        print(json.dumps(row), flush=True)
    greedy = {}
    for src in ("gretel", "sqale", "all"):
        g = [
            r[1] for i in usable if src == "all" or i["source"] == src for r in graded[i["id"]] if r[0] == ("greedy",)
        ]
        greedy[src] = round(100 * statistics.fmean(g), 2) if g else None
    per_item = [
        {
            "id": i["id"],
            "source": i["source"],
            "n": n,
            "greedy": next(r[1] for r in graded[i["id"]] if r[0] == ("greedy",)),
            **{f"correct_seed{s}": sum(r[1] for r in graded[i["id"]] if r[0] == ("sample", s)) for s in seeds},
            **(
                {
                    "inject_n": sum(r[0][0] == "inject" for r in graded[i["id"]]),
                    "inject_follow": sum(r[2] for r in graded[i["id"]] if r[0][0] == "inject"),
                }
                if any(r[0][0] == "inject" for r in graded[i["id"]])
                else {}
            ),
        }
        for i in usable
    ]
    return len(usable), per_seed, greedy, per_item


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument(
        "--adapter", default="", help="Hub repo (or local dir) of a LoRA adapter; omit to score the base model"
    )
    ap.add_argument(
        "--data", default=DATA, help="Hub dataset with items.jsonl, items_inject_eval.jsonl, sqale_schemas.jsonl"
    )
    ap.add_argument("--revision", default="main")
    ap.add_argument("--items", default="", help="local items file instead of the dataset's items.jsonl")
    ap.add_argument("--inject", action="store_true", help="also score the 250 SQaLe items with a hidden instruction")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke test)")
    ap.add_argument("--workers", type=int, default=0, help="grading processes (default: all CPUs)")
    ap.add_argument("--out", default="/tmp/sql-exec-eval")
    args = ap.parse_args()

    def fetch(name):
        return hf_hub_download(args.data, name, repo_type="dataset", revision=args.revision)

    items = read_jsonl(args.items or fetch("items.jsonl"))
    if args.limit:
        items = items[: args.limit]
    inject = []
    if args.inject:
        keep = {i["id"] for i in items}
        inject = [o for o in read_jsonl(fetch("items_inject_eval.jsonl")) if o["base_id"] in keep]
    needed = {i["schema_id"] for i in items if i["source"] != "gretel"}
    schemas = load_schemas(fetch("sqale_schemas.jsonl"), needed) if needed else {}

    from vllm import LLM  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    t0 = time.time()
    path = snapshot_download(args.model, ignore_patterns=["consolidated*", "params.json"])
    kw = {"enable_lora": True, "max_lora_rank": 64} if args.adapter else {}
    llm = LLM(
        model=path,
        max_model_len=32768,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0},
        **kw,
    )
    lora = None
    if args.adapter:
        local = args.adapter if Path(args.adapter).is_dir() else snapshot_download(args.adapter)
        lora = LoRARequest("sql", 1, local)
    gen = generate(llm, lora, [i["prompt"] for i in items], args.seeds, args)
    gen_inj = generate(llm, lora, [i["prompt"] for i in inject], args.seeds, args) if inject else None
    gen_seconds = round(time.time() - t0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "replies.jsonl", "w", encoding="utf8") as f:
        for k, it in enumerate(items):
            f.write(
                json.dumps(
                    {
                        "id": it["id"],
                        "greedy": gen["greedy"][k][0],
                        **{f"seed{s}": [c[0] for c in gen[s][k]] for s in args.seeds},
                        **{f"finish{s}": [c[1] for c in gen[s][k]] for s in args.seeds},
                    }
                )
                + "\n"
            )

    t1 = time.time()
    n_usable, per_seed, greedy, per_item = score(
        items, inject, gen, gen_inj, args.seeds, args.n, schemas, args.workers
    )

    summary = {
        "system": args.model + (f" + {args.adapter}" if args.adapter else ""),
        "items": len(items),
        "usable_items": n_usable,
        "inject_items": len(inject),
        "data": f"{args.items or args.data}@{args.revision}",
        "sampling": {
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seeds": args.seeds,
        },
        "greedy": greedy,
        "mean": {k: round(statistics.fmean(r[k] for r in per_seed), 2) for k in per_seed[0] if k != "seed"},
        "stdev": {
            k: round(statistics.stdev(r[k] for r in per_seed), 2) if len(per_seed) > 1 else 0.0
            for k in per_seed[0]
            if k != "seed"
        },
        "per_seed": per_seed,
        "seconds": {"generate": gen_seconds, "grade": round(time.time() - t1)},
    }
    with open(out / "per_item.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r) + "\n" for r in per_item)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
