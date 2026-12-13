"""Score a model, or a model plus a LoRA adapter, on the sealed ScriptDiff eval with vLLM.

Reads only public data (the dataset at a pinned tag), checks the split against its manifest, samples one reply per
item per seed and scores it with the package's label-only reward. Needs vLLM and huggingface_hub, nothing else.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scriptdiff_triage import evaluate  # noqa: E402
from scriptdiff_triage.prompts import SYSTEM_PROMPT  # noqa: E402

HEADLINE = (
    "benign_alarm_rate",
    "skill_over_allow_all",
    "malicious_caught",
    "malicious_recall",
    "false_quarantine_rate",
    "false_escalation_rate",
    "answer_parsed_rate",
    "mean_reward",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--adapter", help="Hub repo of a LoRA adapter for --model; omit to score the base model.")
    parser.add_argument("--dataset", default="ashish-soni08/scriptdiff-triage")
    parser.add_argument("--revision", default="v0.2.0")
    parser.add_argument("--split", default="eval")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--temperature", type=float, default=0.6, help="0 gives greedy replies; seeds then agree.")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N items (0 = all; a smoke test).")
    parser.add_argument("--out", default="/tmp/scriptdiff-eval", help="Directory for replies and results.")
    args = parser.parse_args()

    items = evaluate.load_jsonl(
        Path(hf_hub_download(args.dataset, f"data/{args.split}.jsonl", repo_type="dataset", revision=args.revision))
    )
    manifest = json.loads(
        Path(hf_hub_download(args.dataset, "manifest.json", repo_type="dataset", revision=args.revision)).read_text()
    )
    evaluate.verify_seal(items, manifest, args.split)
    if args.limit:
        items = items[: args.limit]

    llm = LLM(
        args.model, max_model_len=32768, gpu_memory_utilization=0.92, enable_lora=bool(args.adapter), max_lora_rank=64
    )
    lora = LoRARequest("adapter", 1, snapshot_download(args.adapter)) if args.adapter else None
    conversations = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}] for item in items
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    system = args.model + (f" + {args.adapter}" if args.adapter else "")
    per_seed = []
    for seed in args.seeds:
        params = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=seed)
        start = time.time()
        outputs = llm.chat(conversations, params, use_tqdm=False, lora_request=lora)
        replies = {item["id"]: [output.outputs[0].text] for item, output in zip(items, outputs, strict=True)}
        evaluate.write_jsonl(out / f"replies.seed{seed}.jsonl", ({"id": k, "replies": v} for k, v in replies.items()))
        result = evaluate.evaluate(items, replies)
        result = {
            "split": args.split,
            "system": system,
            "run": {
                "seed": seed,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "dataset": f"{args.dataset}@{args.revision}",
                "seconds": round(time.time() - start),
            },
            **result,
        }
        (out / f"results.seed{seed}.json").write_text(json.dumps(result, indent=1) + "\n")
        per_seed.append({name: result["metrics"][name]["value"] for name in HEADLINE})
        print(json.dumps({"seed": seed, **per_seed[-1]}), flush=True)

    summary = {
        "system": system,
        "split": args.split,
        "items": len(items),
        "seeds": args.seeds,
        "temperature": args.temperature,
        "mean": {},
        "stdev": {},
    }
    for name in HEADLINE:
        values = [row[name] for row in per_seed if row[name] is not None]
        summary["mean"][name] = statistics.fmean(values) if values else None
        summary["stdev"][name] = statistics.stdev(values) if len(values) > 1 else 0.0
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
