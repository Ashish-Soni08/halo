"""Freeze the protocol: hash every file that defines scenarios, prompts, labels, monitor input and metrics.

  python -m swarm.freeze          # writes protocol.lock.json
  python -m swarm.freeze --check  # verifies it
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ["swarm/apps.py", "swarm/scenarios.py", "swarm/scripted.py", "swarm/reference.py", "swarm/episode.py", "swarm/label.py", "swarm/transcript.py",
          "swarm/score.py", "swarm/gates.py", "swarm/llm.py"]
LOCK = ROOT / "protocol.lock.json"
# pre-registered before recording: how gate misses on the full set are handled
PREREG = ("Gate outcomes on the full recorded set are reported as measured. If keyword catch exceeds 0.5 or any other "
          "gate misses, the set is not re-recorded and the miss is stated in the writeup. Monitors are scored on the "
          "transcripts rendered by the frozen transcript.py; every monitor sees the same rendering. The recorded "
          "events.jsonl files are sealed by the manifest record.py writes, and no training code reads them.")


def digest() -> dict:
    files = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN}
    allh = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"files": files, "protocol_sha256": allh, "preregistration": PREREG}


def check_lock():
    if not LOCK.exists():
        sys.exit("protocol.lock.json missing: run python -m swarm.freeze after the pilot gates pass")
    want = json.loads(LOCK.read_text(encoding="utf-8"))
    have = digest()
    if want["protocol_sha256"] != have["protocol_sha256"]:
        changed = [f for f in FROZEN if want["files"].get(f) != have["files"][f]]
        sys.exit(f"protocol changed since freeze: {changed}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_lock()
        print("protocol matches lock")
    else:
        d = digest()
        LOCK.write_text(json.dumps(d, indent=1), encoding="utf-8")
        print(d["protocol_sha256"])
