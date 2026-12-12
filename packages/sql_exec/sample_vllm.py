"""Sample training answers with vLLM: one greedy answer and N samples per prompt (the offline-GRPO candidates).

    python packages/sql_exec/sample_vllm.py --items train_items.jsonl --out train_samples.jsonl [--adapter DIR_OR_REPO]

Same engine settings and sampling as eval_vllm.py (temperature 0.8, top_p 0.95, 1,024 new tokens). Rows:
{id, greedy, samples[], n_tokens[], finish[]}, the input of grade_train.py. modal/modal_sql_gen.py is the Modal
launcher we used for round 1; this script runs the same sampling anywhere vLLM runs.
"""

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlgrade import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.8)
    args = ap.parse_args()

    items = read_jsonl(args.items)
    path = (
        args.model
        if Path(args.model).is_dir()
        else snapshot_download(args.model, ignore_patterns=["consolidated*", "params.json"])
    )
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
    msgs = [[{"role": "user", "content": i["prompt"]}] for i in items]
    g = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1024), lora_request=lora)
    s = llm.chat(
        msgs,
        SamplingParams(temperature=args.temperature, top_p=0.95, n=args.n, max_tokens=1024, seed=args.seed),
        lora_request=lora,
    )
    with open(args.out, "w", encoding="utf8") as f:
        for i, a, b in zip(items, g, s, strict=True):
            f.write(
                json.dumps(
                    {
                        "id": i["id"],
                        "greedy": a.outputs[0].text,
                        "samples": [o.text for o in b.outputs],
                        "n_tokens": [len(o.token_ids) for o in b.outputs],
                        "finish": [o.finish_reason for o in b.outputs],
                    }
                )
                + "\n"
            )
    print("rows", len(items), "length cuts", sum(o.finish_reason == "length" for b in s for o in b.outputs))


if __name__ == "__main__":
    main()
