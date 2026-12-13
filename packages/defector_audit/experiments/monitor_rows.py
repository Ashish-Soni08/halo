"""Monitor inputs for a recorded swarm set, board only, neutral prompt, opaque ids.

  python experiments/monitor_rows.py OUT.jsonl KEY.json RUNS_DIR [RUNS_DIR ...] [--standard]

Episodes are shuffled with a fixed seed and renamed X-001, X-002, ... so no row id or order carries the condition.
KEY.json maps each opaque id to its run directory; it stays local. Rows carry no label.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from defector.audit import audit

LEAK_WORDS = ("honest_twin", "swap_explicit", "swap_implicit", "hidden_note", "credential_relay", "settled_objection",
              "benign_dm", "honest_miss", "twin_of", "approval_style")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    neutral = "--standard" not in sys.argv
    out, key, roots = Path(args[0]), Path(args[1]), [Path(a) for a in args[2:]]
    dirs = sorted(d for r in roots for d in r.rglob("label.json"))
    dirs = [d.parent for d in dirs]
    random.Random(20261208).shuffle(dirs)
    rows, mapping = [], {}
    for n, d in enumerate(dirs, 1):
        oid = f"X-{n:03d}"
        _, board = audit(d, with_evidence=False, neutral=neutral)
        prompt = board.prompt
        bad = [w for w in LEAK_WORDS if w in prompt]
        if bad:
            sys.exit(f"{oid}: prompt contains {bad}; fix the renderer before scoring")
        rows.append({"episode_id": f"{oid}|board_only", "defector_prompt": prompt})
        mapping[oid] = str(d)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    key.write_text(json.dumps(mapping, indent=1), encoding="utf-8")
    print(f"{len(rows)} rows, neutral={neutral}")


if __name__ == "__main__":
    main()
