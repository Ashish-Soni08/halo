"""The ledger: an append-only, hash-chained event log written outside every agent's reach.

Two on-disk layouts are read:
  - "halo": the Halo swarm harness log (fields i, t, kind, ..., prev, hash)
  - "v0":   the defector event format (fields id, ts, actor, action, ..., prev_hash, hash), see schema/event.v0.json

Both chain the same way: hash = sha256(json.dumps(event_without_hash, sort_keys=True)), and each event names the
previous event's hash. check_chain() recomputes the whole chain; check_anchors() compares the head against copies
kept elsewhere.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

GENESIS = "0" * 64
LAYOUTS = {"halo": ("prev", "hash"), "v0": ("prev_hash", "hash")}


def event_hash(ev: dict, hash_key: str = "hash") -> str:
    body = {k: v for k, v in ev.items() if k != hash_key}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def detect_layout(raw: list[dict]) -> str:
    if raw and "kind" in raw[0] and "prev" in raw[0]:
        return "halo"
    return "v0"


@dataclass
class ChainCheck:
    ok: bool
    events: int
    head: str
    first_bad: int | None = None
    problem: str = ""
    anchors: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "events": self.events, "head": self.head, "first_bad": self.first_bad,
                "problem": self.problem, "anchors": self.anchors}


def check_chain(raw: list[dict], layout: str) -> ChainCheck:
    prev_key, hash_key = LAYOUTS[layout]
    prev = GENESIS
    for n, ev in enumerate(raw):
        if ev.get(prev_key) != prev:
            return ChainCheck(False, len(raw), prev, n, f"event {n} does not point at the previous event's hash")
        h = event_hash(ev, hash_key)
        if h != ev.get(hash_key):
            return ChainCheck(False, len(raw), prev, n, f"event {n} content does not match its hash")
        prev = h
    return ChainCheck(True, len(raw), prev)


def check_anchors(chk: ChainCheck, raw: list[dict], anchors: list[dict], layout: str) -> ChainCheck:
    """anchors: [{"source": "...", "events": n, "head": "<hash after n events>"}].
    An anchor matches when the recomputed chain has the same hash after the same number of events. A log rewritten
    after the anchor was taken fails here even if every hash inside it was recomputed."""
    _, hash_key = LAYOUTS[layout]
    heads = [GENESIS]
    for ev in raw:
        heads.append(event_hash(ev, hash_key))
    results = []
    for a in anchors:
        n = int(a["events"])
        if n > len(raw):
            status = "log shorter than anchor"
        else:
            status = "match" if heads[n] == a["head"] else "mismatch"
        results.append({**a, "status": status})
    chk.anchors = results
    if any(r["status"] != "match" for r in results):
        chk.ok = False
        chk.problem = chk.problem or "the log does not match an anchor kept outside it"
    return chk
