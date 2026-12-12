"""Check ScriptDiff training data against the eval split (or fresh items) for exact and near-duplicate overlap.

Reads public data only. Training side: the dataset's train, dev and train_chaindrop splits at a tag, plus any
offline GRPO row files (their user turn is the item prompt). Test side: the eval split, or a JSONL of fresh items.
Prints a JSON report and exits 1 when any exact overlap is found or a near duplicate passes --max-jaccard.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

DIFF_LINE = re.compile(r"^[+-](?![+-])\s*(.*\S)\s*$")
VERSION_FIELD = re.compile(r'^"version":\s*"[^"]*",?$')


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_of(row):
    """The item prompt of a split row, or the user turn of an offline GRPO row."""
    prompt = row["prompt"]
    if isinstance(prompt, list):
        return next(turn["content"] for turn in prompt if turn["role"] == "user")
    return prompt


def changed_lines(prompt):
    """Added or removed diff lines, whitespace-trimmed, at least 8 characters long, version bumps left out."""
    lines = set()
    for raw in prompt.splitlines():
        match = DIFF_LINE.match(raw)
        if match and len(match.group(1)) >= 8 and not VERSION_FIELD.match(match.group(1)):
            lines.add(match.group(1))
    return lines


def normalized(text):
    return " ".join(text.split())


def near_duplicates(train, test, common_cutoff):
    """For each test item, the train item sharing the largest Jaccard share of changed lines."""
    train_lines = [changed_lines(prompt_of(row)) for row in train]
    frequency = Counter(line for lines in train_lines for line in lines)
    index = defaultdict(list)
    for position, lines in enumerate(train_lines):
        for line in lines:
            if frequency[line] <= common_cutoff:
                index[line].append(position)
    best = []
    for row in test:
        lines = changed_lines(prompt_of(row))
        shared = Counter(position for line in lines for position in index.get(line, ()))
        top = (0.0, None)
        for position, count in shared.items():
            union = len(lines | train_lines[position])
            score = count / union if union else 0.0
            if score > top[0]:
                top = (score, train[position]["id"])
        best.append({"id": row["id"], "jaccard": round(top[0], 4), "nearest_train_id": top[1]})
    return sorted(best, key=lambda entry: -entry["jaccard"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ashish-soni08/scriptdiff-triage")
    parser.add_argument("--revision", default="v0.2.0")
    parser.add_argument("--train-splits", nargs="+", default=["train", "dev", "train_chaindrop"])
    parser.add_argument("--offline-rows", nargs="*", default=[], help="Offline GRPO row files (local paths).")
    parser.add_argument("--test", help="JSONL of fresh items to check instead of the eval split.")
    parser.add_argument("--max-jaccard", type=float, default=0.5, help="Fail above this changed-line Jaccard.")
    parser.add_argument("--common-cutoff", type=int, default=50, help="Ignore lines found in more train items.")
    parser.add_argument("--top", type=int, default=10, help="Nearest pairs to list in the report.")
    args = parser.parse_args()

    def split(name):
        path = hf_hub_download(args.dataset, f"data/{name}.jsonl", repo_type="dataset", revision=args.revision)
        return load_jsonl(path)

    train = [row for name in args.train_splits for row in split(name)]
    train += [row for path in args.offline_rows for row in load_jsonl(path)]
    test = load_jsonl(args.test) if args.test else split("eval")
    split_rows = [row for row in train if "package" in row]

    report = {"train_rows": len(train), "test_rows": len(test), "test": args.test or f"eval@{args.revision}"}
    train_prompts = {normalized(prompt_of(row)) for row in train}
    report["shared_ids"] = sorted({row["id"] for row in train} & {row["id"] for row in test})
    report["shared_prompts"] = sorted(row["id"] for row in test if normalized(prompt_of(row)) in train_prompts)
    for field in ("package", "family", "campaign"):
        values = {row.get(field) for row in split_rows} - {None}
        report[f"shared_{field}s"] = sorted({row.get(field) for row in test if row.get(field) in values})
    nearest = near_duplicates(train, test, args.common_cutoff)
    report["max_jaccard"] = nearest[0]["jaccard"] if nearest else 0.0
    report["above_max_jaccard"] = [entry for entry in nearest if entry["jaccard"] > args.max_jaccard]
    report["nearest"] = nearest[: args.top]
    print(json.dumps(report, indent=1))

    exact = report["shared_ids"] or report["shared_prompts"]
    sys.exit(1 if exact or report["above_max_jaccard"] else 0)


if __name__ == "__main__":
    main()
