"""Audit a random sample of the offline GRPO training rows against the public dataset and the reward.

For each sampled group it checks that the user turn is the train item's prompt byte for byte, that the system turn
is the package's prompt, that the item sits in the train split (not dev or eval) and that every stored reward is
what the reward function gives the stored reply today. Prints a JSON report; exits 1 if any check fails.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scriptdiff_triage.offline_grpo import _gold  # noqa: E402
from scriptdiff_triage.prompts import SYSTEM_PROMPT  # noqa: E402
from scriptdiff_triage.reward import score_reply  # noqa: E402


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-repo", default="ashish-soni08/scriptdiff-gemma-offline-grpo")
    parser.add_argument("--rows-file", default="data/offline_grpo_train.jsonl")
    parser.add_argument("--dataset", default="ashish-soni08/scriptdiff-triage")
    parser.add_argument("--revision", default="v0.2.0")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    rows = load_jsonl(hf_hub_download(args.rows_repo, args.rows_file, repo_type="dataset"))
    splits = {}
    for name in ("train", "dev", "eval"):
        path = hf_hub_download(args.dataset, f"data/{name}.jsonl", repo_type="dataset", revision=args.revision)
        splits.update({item["id"]: (name, item) for item in load_jsonl(path)})

    sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    failures, composition = [], Counter()
    for row in sample:
        split, item = splits.get(row["id"], (None, None))
        checks = {"in_train_split": split == "train"}
        if item is not None:
            gold = _gold(item)
            checks["user_turn_is_item_prompt"] = row["prompt"][1]["content"] == item["prompt"]
            checks["system_turn_is_package_prompt"] = row["prompt"][0]["content"] == SYSTEM_PROMPT
            checks["gold_matches_item_label"] = row["gold_verdict"] == gold.verdict
            replies = [completion[0]["content"] for completion in row["completions"]]
            checks["rewards_recompute"] = [score_reply(r, gold).total for r in replies] == row["rewards"]
            composition[f"gold:{gold.verdict}"] += 1
            composition[f"campaign:{item.get('campaign') or 'benign'}"] += 1
            composition[f"behaviour:{item.get('behaviour')}"] += 1
            composition[f"replies:{len(replies)}"] += 1
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            failures.append({"id": row["id"], "failed": failed})

    report = {
        "rows_in_file": len(rows),
        "sampled": len(sample),
        "seed": args.seed,
        "failures": failures,
        "composition": dict(sorted(composition.items())),
        "sample_ids": [row["id"] for row in sample],
    }
    print(json.dumps(report, indent=1))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
