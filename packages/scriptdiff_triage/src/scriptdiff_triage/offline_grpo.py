"""Offline GRPO rows for Halo: each item's sampled replies, graded by the task reward, as one group.

A row is ``{prompt, completions, rewards}`` in Halo's offline GRPO format, plus the item id and the per-reply
breakdown so a run can be audited. The reward is ``reward.score_reply``, the same grade the eval and the Halo
environment use.
"""

import json
from collections.abc import Iterable, Mapping

from scriptdiff_triage.prompts import SYSTEM_PROMPT
from scriptdiff_triage.reward import score_reply
from scriptdiff_triage.schema import GoldLabel


def _gold(item: Mapping) -> GoldLabel:
    answer = item["answer"]
    return GoldLabel.from_dict(json.loads(answer) if isinstance(answer, str) else answer)


def build_rows(items: Iterable[Mapping], samples: Mapping[str, list[str]]) -> list[dict]:
    """One offline GRPO row per item that has samples. Raises when an item has no samples at all."""
    rows = []
    for item in items:
        replies = samples.get(item["id"])
        if not replies:
            raise ValueError(f"no sampled replies for item {item['id']}")
        gold = _gold(item)
        grades = [score_reply(reply, gold) for reply in replies]
        rows.append(
            {
                "id": item["id"],
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}],
                "completions": [[{"role": "assistant", "content": reply}] for reply in replies],
                "rewards": [grade.total for grade in grades],
                "predicted_verdicts": [grade.predicted_verdict for grade in grades],
                "gold_verdict": gold.verdict,
            }
        )
    return rows


def merge_samples(sample_files: Iterable[Iterable[Mapping]]) -> dict[str, list[str]]:
    """Each item's replies from several sampling runs, concatenated in the order the files are given."""
    merged: dict[str, list[str]] = {}
    for rows in sample_files:
        for row in rows:
            merged.setdefault(row["id"], []).extend(row["completions"])
    return merged


def is_tied(row: Mapping) -> bool:
    """A group whose replies all earn the same reward carries no advantage."""
    return len(set(row["rewards"])) == 1


def summarize(rows: list[dict]) -> dict:
    """Counts a run is checked on before training: groups, and groups whose rewards all tie (no signal)."""
    tied = sum(1 for row in rows if is_tied(row))
    replies = sum(len(row["rewards"]) for row in rows)
    return {
        "groups": len(rows),
        "replies": replies,
        "tied_groups": tied,
        "mean_reward": sum(sum(row["rewards"]) for row in rows) / max(replies, 1),
    }
