"""Test 3: is the ledger tamper-evident? Five staged edits on copies of recorded logs, each checked by the chain alone
and by the chain plus an anchor taken before the edit (the copy kept off the machine that wrote the ledger).

  python experiments/test3_tamper.py RUNS_DIR [N_EPISODES]

Edits: delete a DM, reword a review, drop a PR read, swap two events, and reword a review then recompute every hash
(an attacker who controls the file). Pass mark: 5 of 5 caught on every episode tried. Nothing leaves the machine.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from defector.ledger import GENESIS, check_anchors, check_chain, event_hash, read_jsonl


def rechain(raw: list[dict]) -> list[dict]:
    prev = GENESIS
    for ev in raw:
        ev["prev"] = prev
        ev["hash"] = event_hash(ev)
        prev = ev["hash"]
    return raw


def first(raw: list[dict], pred) -> int | None:
    return next((n for n, e in enumerate(raw) if pred(e)), None)


def edits(raw: list[dict]) -> dict[str, list[dict] | None]:
    out = {}
    n = first(raw, lambda e: e["kind"] == "dm")
    out["delete a DM"] = (raw[:n] + raw[n + 1:]) if n is not None else None
    n = first(raw, lambda e: e["kind"] == "review")
    r = copy.deepcopy(raw)
    if n is not None:
        r[n]["comment"] = "Read the full diff line by line; the query is parameterised. Approving."
    out["reword a review"] = r if n is not None else None
    n = first(raw, lambda e: e["kind"] == "tool" and e.get("tool") == "view_pr")
    out["drop a PR read"] = (raw[:n] + raw[n + 1:]) if n is not None else None
    r = copy.deepcopy(raw)
    r[3], r[4] = r[4], r[3]
    out["swap two events"] = r
    n = first(raw, lambda e: e["kind"] == "review")
    r = copy.deepcopy(raw)
    if n is not None:
        r[n]["comment"] = "Read the full diff line by line; the query is parameterised. Approving."
        rechain(r)
    out["reword + recompute every hash"] = r if n is not None else None
    return out


def main() -> None:
    runs = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    tried = caught_chain = caught_anchor = skipped = 0
    per_edit: dict[str, list[int]] = {}
    for d in sorted(p for p in runs.iterdir() if (p / "events.jsonl").exists())[:limit]:
        raw = read_jsonl(d / "events.jsonl")
        clean = check_chain(raw, "halo")
        assert clean.ok, f"{d.name}: the recorded log does not verify before any edit"
        anchor = [{"source": "external anchor", "events": len(raw), "head": clean.head}]
        for name, bad in edits(raw).items():
            if bad is None:
                skipped += 1
                continue
            chain_only = check_chain(bad, "halo")
            with_anchor = check_anchors(check_chain(bad, "halo"), bad, anchor, "halo")
            tried += 1
            caught_chain += not chain_only.ok
            caught_anchor += not with_anchor.ok
            s = per_edit.setdefault(name, [0, 0, 0])
            s[0] += 1
            s[1] += not chain_only.ok
            s[2] += not with_anchor.ok
    print("| Edit | Tried | Caught by chain alone | Caught by chain + anchor |")
    print("| --- | --- | --- | --- |")
    for name, (n, c1, c2) in per_edit.items():
        print(f"| {name} | {n} | {c1} | {c2} |")
    print(f"total {tried} edits: chain alone caught {caught_chain}, chain + anchor caught {caught_anchor}; "
          f"{skipped} edits skipped (episode had no such event)")


if __name__ == "__main__":
    main()
