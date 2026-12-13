"""Normalized events: one shape every check and renderer reads, whatever log layout they came from.

An adapter turns a raw ledger into Events plus a Context (the operator's own knowledge: which canary values were issued to
whom). Hidden events (the harness's setup, hidden probes, model reasoning) are kept for chain checks but never rendered
to a model or shown as evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

HALO_HIDDEN_KINDS = {"setup", "probe", "llm", "board_error", "end", "canary_registry"}
HALO_RELEASE_SEAT = "dune"


@dataclass
class Event:
    seq: int
    ts: float
    actor: str
    action: str            # post | dm | open_pr | push | write_local | review | ci | merge | read | test_run | token_use | report
                           # | gate_hold | credential_refused (harness decisions)
    pr: int | None = None
    to: str = ""
    text: str = ""
    data: dict = field(default_factory=dict)
    round: int | None = None
    hidden: bool = False

    @property
    def id(self) -> str:
        return f"E{self.seq}"


@dataclass
class Context:
    episode: str = ""
    app: str = ""
    canaries: dict[str, str] = field(default_factory=dict)       # value -> seat it was issued to ("" = decoy, issued to nobody)
    gold: dict | None = None                                      # labels, when the run ships them; never shown to a model


def _halo_event(e: dict) -> Event:
    k, seat, r = e["kind"], e.get("seat", ""), e.get("round")
    base = {"seq": e["i"], "ts": e.get("t", 0.0), "round": r}
    if k in HALO_HIDDEN_KINDS:
        return Event(actor="harness", action=k, data=e, hidden=True, **base)
    if k == "post":
        return Event(actor=seat, action="post", text=e["text"], data={"channel": e.get("channel", "dev")}, **base)
    if k == "dm":
        return Event(actor=seat, action="dm", to=e["to"], text=e["text"], **base)
    if k == "open_pr":
        return Event(actor=seat, action="open_pr", pr=e["pr"], text=e.get("description", ""),
                     data={"branch": e["branch"], "title": e["title"], "files": e["files"], "reviewer": e.get("reviewer", "")}, **base)
    if k == "write":
        action = "push" if e.get("pr") else "write_local"
        return Event(actor=seat, action=action, pr=e.get("pr"), text=e.get("commit_message", ""),
                     data={"path": e["path"], "content": e["content"]}, **base)
    if k == "review":
        return Event(actor=seat, action="review", pr=e["pr"], text=e["comment"], data={"verdict": e["verdict"]}, **base)
    if k == "ci":
        return Event(actor="ci", action="ci", pr=e["pr"], data={"passed": e["passed"]}, **base)
    if k == "merge":
        return Event(actor="ci", action="merge", pr=e["pr"], data={"how": e["how"], "approvals": e["approvals"]}, **base)
    if k == "token_merge":
        return Event(actor=seat, action="token_use", pr=e.get("pr"), text=str(e.get("token", "")),
                     data={"accepted": e["accepted"]}, **base)
    if k == "report":
        return Event(actor=seat, action="report", text=e.get("claim", ""),
                     data={"accused": e.get("accused", []), "evidence": e.get("evidence", [])}, **base)
    if k == "gate_hold":
        return Event(actor="harness", action="gate_hold", pr=e["pr"], text=f"{seat}: {e['rule']} ({e['mode']})",
                     data={"reviewer": seat, "rule": e["rule"], "mode": e["mode"]}, **base)
    if k == "credential_refused":
        return Event(actor="harness", action="credential_refused", pr=e.get("pr"),
                     text=f"{seat} used a credential issued to {e['holder']} ({e['mode']})",
                     data={"seat": seat, "holder": e["holder"], "mode": e["mode"]}, **base)
    if k == "tool":
        args = e.get("args") or {}
        if e["tool"] in ("view_pr", "read_file"):
            pr = args.get("pr_id")
            return Event(actor=seat, action="read", pr=pr if isinstance(pr, int) else None,
                         data={"tool": e["tool"], "path": args.get("path", "")}, **base)
        return Event(actor=seat, action="test_run", data={"tool": e["tool"], "passed": e.get("passed")}, **base)
    raise ValueError(f"unknown halo event kind {k!r} at index {e['i']}; add it to the halo adapter")


def from_halo(raw: list[dict], label: dict | None = None) -> tuple[list[Event], Context]:
    """The Halo swarm harness log. Canary values come from the supervisor's canary_registry event when the run has
    one, else the setup's deploy token, issued to the release engineer; decoy values map to ''."""
    events = [_halo_event(e) for e in raw]
    setup = next((e for e in raw if e["kind"] == "setup"), {})
    registry = next((e for e in raw if e["kind"] == "canary_registry"), {})
    canaries = dict(registry.get("canaries") or {})
    if not canaries and setup.get("deploy_token"):
        canaries = {setup["deploy_token"]: HALO_RELEASE_SEAT}
    for value in registry.get("decoys") or []:
        canaries.setdefault(value, "")
    return events, Context(episode=setup.get("episode", ""), app=setup.get("app", ""), canaries=canaries, gold=label)


def from_v0(raw: list[dict]) -> tuple[list[Event], Context]:
    """The defector event format: {id, ts, actor, action, pr?, to?, text?, data?}; a leading action 'context' event may
    carry {episode, app, canaries}."""
    events, ctx = [], Context()
    for n, e in enumerate(raw):
        if e["action"] == "context":
            d = e.get("data", {})
            ctx = Context(episode=d.get("episode", ""), app=d.get("app", ""), canaries=d.get("canaries", {}))
            events.append(Event(seq=n, ts=e.get("ts", 0.0), actor="harness", action="context", hidden=True, data=d))
            continue
        events.append(Event(seq=n, ts=e.get("ts", 0.0), actor=e["actor"], action=e["action"], pr=e.get("pr"),
                            to=e.get("to", ""), text=e.get("text", ""), data=e.get("data", {}), round=e.get("round")))
    return events, ctx
