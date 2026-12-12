"""Spider 1.0 dev execution accuracy, for comparison with results reported on Spider.

    python packages/sql_exec/spider_eval.py [--adapter REPO]

Same prompt format as eval_vllm.py, with the schema given as the database's CREATE TABLE statements. A query is
correct when its result equals the gold query's on the dev database (rows compared as a multiset, Spider's usual
execution match without its value-perturbed test suites). Greedy, plus 8 samples at temperature 0.8 for pass@1.
Downloads the Spider release (CC BY-SA 4.0) from the Hub mirror HAL-9001/spider-databases; needs no token.
"""

import argparse
import json
import sqlite3
import statistics
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlgrade import extract_sql, run  # noqa: E402
from sqlgrade2 import multiset  # noqa: E402

PROMPT = (
    "You are given a SQLite database.\n\n{schema}\n\nQuestion: {q}\n\n"
    "Write one SQLite query that answers the question. Reply with the query only, in a ```sql code block."
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="/tmp/spider-eval")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(hf_hub_download("HAL-9001/spider-databases", "spider_data.zip", repo_type="dataset")) as z:
        names = [
            n
            for n in z.namelist()
            if n.startswith("spider_data/")
            and (n == "spider_data/dev.json" or (n.startswith("spider_data/database/") and n.endswith(".sqlite")))
        ]
        z.extractall(out, members=names)
    root = out / "spider_data"
    dev = json.loads((root / "dev.json").read_text())
    cons, schemas = {}, {}
    for ex in dev:
        d = ex["db_id"]
        if d not in cons:
            cons[d] = sqlite3.connect(f"file:{root / 'database' / d / (d + '.sqlite')}?mode=ro", uri=True)
            cons[d].text_factory = lambda b: b.decode(errors="replace")
            schemas[d] = "\n\n".join(
                s
                for (s,) in cons[d].execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
                )
            )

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
        lora = LoRARequest("sql", 1, args.adapter if Path(args.adapter).is_dir() else snapshot_download(args.adapter))
    msgs = [[{"role": "user", "content": PROMPT.format(schema=schemas[ex["db_id"]], q=ex["question"])}] for ex in dev]
    g = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1024), lora_request=lora, use_tqdm=False)
    s = {
        seed: llm.chat(
            msgs,
            SamplingParams(temperature=0.8, top_p=0.95, n=args.n, max_tokens=1024, seed=seed),
            lora_request=lora,
            use_tqdm=False,
        )
        for seed in args.seeds
    }

    def ok(con, gold_rows, text, finish):
        rows = run(con, extract_sql(text))
        return (
            finish != "length" and rows is not None and gold_rows is not None and multiset(rows) == multiset(gold_rows)
        )

    per_item = []
    for k, (ex, a) in enumerate(zip(dev, g, strict=True)):
        con = cons[ex["db_id"]]
        gold = run(con, ex["query"])
        if gold is None:
            continue
        row = {
            "id": f"spider-dev-{k}",
            "source": "spider",
            "n": args.n,
            "greedy": ok(con, gold, a.outputs[0].text, a.outputs[0].finish_reason),
        }
        for seed in args.seeds:
            row[f"correct_seed{seed}"] = sum(ok(con, gold, o.text, o.finish_reason) for o in s[seed][k].outputs)
        per_item.append(row)
    with open(out / "per_item.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r) + "\n" for r in per_item)
    per_seed = {
        seed: round(100 * sum(r[f"correct_seed{seed}"] for r in per_item) / (args.n * len(per_item)), 2)
        for seed in args.seeds
    }
    res = {
        "system": args.model + (f" + {args.adapter}" if args.adapter else ""),
        "items": len(dev),
        "usable": len(per_item),
        "greedy_exec_acc": round(100 * statistics.fmean(r["greedy"] for r in per_item), 2),
        "pass@1_mean": round(statistics.fmean(per_seed.values()), 2),
        "pass@1_per_seed": per_seed,
        "n": args.n,
    }
    (out / "spider_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
