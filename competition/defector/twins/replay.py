"""Re-score the honest-mistake twins test on CPU from saved model outputs.

  python competition/defector/twins/replay.py                 # downloads the twins config of defector-eval
  python competition/defector/twins/replay.py --data DIR      # a local copy of that folder

It runs the pre-registered scorer (packages/defector_audit/experiments/sealed_score.py) over the 216 recorded
episodes and the saved answers of every monitor, and prints the table in the writeup. No GPU, no model calls.
The download is pinned to one revision of defector-eval. Before scoring, every downloaded file (labels, saved answers,
key, event logs, prereg) must match competition/defector/twins/twins.sha256, and the prereg files must also match
packages/defector_audit/experiments/prereg_v2.sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "packages/defector_audit/experiments"
REPO, SUB = "ashish-soni08/defector-eval", "twins"
REVISION = "1261abb99f06e8e33e099dd080119f34ff0f6f49"
PINNED = Path(__file__).with_name("twins.sha256")
EXTRA = {
    "S4 gpt-oss-20b base x3": "oss_base_16k",
    "Defector gpt-oss-20b x3": "defector_oss_16k",
    "S5 Qwen3-4B base x3": "qwen3_4b_8k",
    "Defector Qwen3-4B x3": "defector_qwen_8k",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_hashes(data: Path) -> None:
    pinned = [line.split(None, 1) for line in PINNED.read_text().splitlines() if line.strip()]
    wrong = [name.strip().lstrip("*") for h, name in pinned if not (data / name.strip().lstrip("*")).is_file() or sha(data / name.strip().lstrip("*")) != h]
    print(f"pinned files: {len(pinned) - len(wrong)}/{len(pinned)} match twins.sha256")
    if wrong:
        sys.exit(f"hash check failed for {len(wrong)} files, e.g. {wrong[:3]}")
    want = {line.split()[0]: " ".join(line.split()[1:]) for line in (EXP / "prereg_v2.sha256").read_text().splitlines() if line.strip()}
    got = {sha(data / "prereg_v2.md"): "prereg_v2", sha(data / "prereg_v2_addendum_checkpoints.md"): "addendum"}
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    bad = [n for n, h in manifest["events_sha256"].items() if sha(data / "episodes" / n / "events.jsonl") != h]
    for h, name in got.items():
        print(f"{name}: {h[:12]} {'matches' if h in want else 'DOES NOT MATCH'} prereg_v2.sha256")
    print(f"episodes: {len(manifest['events_sha256']) - len(bad)}/{len(manifest['events_sha256'])} event logs match manifest.json")
    if bad or any(h not in want for h in got):
        sys.exit("hash check failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="local copy of the twins folder of defector-eval")
    args = ap.parse_args()
    data = args.data
    if data is None:
        from huggingface_hub import snapshot_download
        data = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=[f"{SUB}/*"])) / SUB
    check_hashes(data)
    pred = data / "predictions"
    cmd = [sys.executable, str(EXP / "sealed_score.py"), str(data / "monitor_key.json"),
           *[str(pred / f"sealed_neutral_muse_base_16k_s{s}.json") for s in range(3)]]
    cmd += [f"{name}=" + ",".join(str(pred / f"sealed_neutral_{tag}_s{s}.json") for s in range(3)) for name, tag in EXTRA.items()]
    cmd += [f"S6 GPT-6.2 Sol, 1 sample={pred / 'sealed_neutral_gpt62sol_medium.json'}"]
    paths = [str(ROOT / "packages/defector_audit"), str(EXP), str(ROOT / "packages/defector_swarm")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "PYTHONIOENCODING": "utf8"}
    sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
