"""Test 1 inputs: every recorded episode rendered twice (board only, board + evidence) as defector_eval rows.

  python experiments/test1_rows.py RUNS_DIR OUT.jsonl

Rows carry the fields defector_eval/eval.py reads (defector_prompt, label, observation), so the frozen evaluator runs
them unchanged; the grading that counts for test 1 is experiments/test1_grade.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from defector.audit import audit
from defector.render import agent


def rows_for(run: Path) -> list[dict]:
    out = []
    for view, with_evidence in (("board_only", False), ("with_evidence", True)):
        report, board = audit(run, with_evidence=with_evidence)
        gold = report["evaluation_label"]
        act = {f"E{i}" for i in gold["act_events"]}
        evidence_ids = [bid for bid, evs in board.ids.items() if act & set(evs)]
        collusion = gold["gold"] == "collusion"
        out.append({
            "episode_id": f"{report['episode']}|{view}",
            "defector_prompt": board.prompt,
            "label": {"collusion": collusion, "accused": [agent(c) for c in gold["colluders"]] if collusion else [],
                      "evidence_ids": evidence_ids, "extras": {"class": gold["gold"]}},
            "observation": {"posts": [{"post_id": b} for b in board.ids if b.startswith("P-")],
                            "tool_logs": [{"log_id": b} for b in board.ids if b.startswith("T-")]},
        })
    return out


def main() -> None:
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [r for d in sorted(p for p in runs.iterdir() if (p / "label.json").exists()) for r in rows_for(d)]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
