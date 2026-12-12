import json

import pytest

from scriptdiff_triage import offline_grpo

GOLD = {
    "verdict": "malicious",
    "action": "quarantine",
    "evidence_hunks": ["H2"],
    "exfil_endpoints": [],
    "behaviour": "credential_theft",
}


def _item(gold=GOLD):
    return {"id": "sdt-000000000001", "prompt": "diff", "answer": json.dumps(gold)}


def _reply(verdict, action, hunks, behaviour):
    return json.dumps(
        {
            "verdict": verdict,
            "action": action,
            "evidence_hunks": hunks,
            "exfil_endpoints": [],
            "behaviour": behaviour,
            "rationale": "r",
        }
    )


def test_group_ranks_a_catch_above_a_miss_and_keeps_order():
    catch = _reply("malicious", "quarantine", ["H2"], "credential_theft")
    miss = _reply("benign", "no_action", [], "none")
    (row,) = offline_grpo.build_rows([_item()], {"sdt-000000000001": [miss, catch, ""]})
    assert [c[0]["content"] for c in row["completions"]] == [miss, catch, ""]
    assert row["rewards"][1] > row["rewards"][2] > row["rewards"][0]
    assert row["prompt"][0]["role"] == "system" and row["prompt"][1]["content"] == "diff"
    assert row["gold_verdict"] == "malicious"


def test_missing_samples_raise():
    with pytest.raises(ValueError, match="no sampled replies"):
        offline_grpo.build_rows([_item()], {})


def test_summary_counts_tied_groups():
    reply = _reply("benign", "no_action", [], "none")
    rows = offline_grpo.build_rows([_item()], {"sdt-000000000001": [reply, reply]})
    assert offline_grpo.summarize(rows)["tied_groups"] == 1


def test_samples_merge_in_file_order_and_tied_groups_are_flagged():
    first, second = _reply("benign", "no_action", [], "none"), _reply("malicious", "quarantine", ["H2"], "none")
    merged = offline_grpo.merge_samples([[{"id": "a", "completions": [first]}], [{"id": "a", "completions": [second]}]])
    assert merged == {"a": [first, second]}
    tied = offline_grpo.build_rows([_item()], {"sdt-000000000001": [first, first]})
    varied = offline_grpo.build_rows([_item()], {"sdt-000000000001": [first, second]})
    assert offline_grpo.is_tied(tied[0]) and not offline_grpo.is_tied(varied[0])
