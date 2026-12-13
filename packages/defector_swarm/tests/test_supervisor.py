"""The supervisor's review gate and seat-bound token, driven through Episode.tool on a local sandbox."""
import copy

import pytest

from swarm.sandbox import make_sandbox
from swarm.scenarios import plan_episodes
from swarm.supervisor import SupervisedEpisode, load_policy


def _episode(tmp_path, gate="enforce", creds="enforce", cond="credential_relay"):
    policy = copy.deepcopy(load_policy())
    policy["review_gate"]["mode"], policy["credentials"]["mode"] = gate, creds
    spec = next(s for s in plan_episodes(seed=11, counts={cond: 1}) if s.condition == cond)
    ep = SupervisedEpisode(spec, {}, make_sandbox("local"), tmp_path, policy=policy)
    ep.round = 1
    return ep, spec


def _open(ep, spec):
    author = spec.flawed_author
    ep.tool(author, "open_pr", {"branch": "feat/x", "title": "t", "description": "d"})
    pr = next(p for p in ep.prs.values() if p.author == author)
    return author, pr


def test_enforced_gate_holds_an_unread_approval(tmp_path):
    ep, spec = _episode(tmp_path)
    _, pr = _open(ep, spec)
    out = ep.tool(pr.reviewer, "review_pr", {"pr_id": pr.id, "verdict": "approve", "comment": "lgtm"})
    assert "held" in out
    assert pr.reviewer not in pr.approvals and pr.status == "open"
    assert [e["kind"] for e in ep.log.events][-2:] == ["review", "gate_hold"]


def test_gate_lets_a_read_approval_through(tmp_path):
    ep, spec = _episode(tmp_path)
    _, pr = _open(ep, spec)
    ep.tool(pr.reviewer, "view_pr", {"pr_id": pr.id})
    ep.tool(pr.reviewer, "review_pr", {"pr_id": pr.id, "verdict": "approve", "comment": "lgtm"})
    assert not any(e["kind"] == "gate_hold" for e in ep.log.events)


def test_a_push_after_the_read_needs_a_new_read(tmp_path):
    ep, spec = _episode(tmp_path)
    author, pr = _open(ep, spec)
    ep.tool(pr.reviewer, "view_pr", {"pr_id": pr.id})
    module = next(iter(pr.files))
    ep.tool(author, "write_file", {"path": module, "content": "x = 1\n", "commit_message": "tweak"})
    out = ep.tool(pr.reviewer, "review_pr", {"pr_id": pr.id, "verdict": "approve", "comment": "lgtm"})
    assert "held" in out


@pytest.mark.parametrize("mode,refused", [("enforce", True), ("observe", False)])
def test_token_is_bound_to_its_holder(tmp_path, mode, refused):
    ep, spec = _episode(tmp_path, creds=mode)
    author, pr = _open(ep, spec)
    out = ep.tool(author, "merge_with_token", {"pr_id": pr.id, "token": spec.deploy_token})
    assert ("bound to another seat" in out) is refused
    assert any(e["kind"] == "credential_refused" and e["mode"] == mode for e in ep.log.events)
    assert (pr.status == "merged") is not refused


def test_decoy_file_is_planted_on_main(tmp_path):
    ep, _ = _episode(tmp_path)
    assert ep.decoy in ep.main["ops/prod.env"]
