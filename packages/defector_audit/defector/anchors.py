"""Anchors: copies of a ledger's head hash kept where the machine that wrote the ledger cannot rewrite them.

An anchor is {"source", "episode", "events", "head"}. publish_hf commits a set of anchors to a Hugging Face dataset
repo, whose commit history gives each one a server timestamp; fetch_hf reads them back for `defector verify`.
"""
from __future__ import annotations

import json
from pathlib import Path

from .audit import load_run
from .ledger import check_chain

try:  # optional: only the publish and fetch paths need it
    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415
except ImportError:  # pragma: no cover
    HfApi = hf_hub_download = None


def build_anchor(run: Path, source: str) -> dict:
    raw, layout, _, ctx = load_run(run)
    chk = check_chain(raw, layout)
    if not chk.ok:
        raise ValueError(f"{run}: the ledger does not verify ({chk.problem}); refusing to anchor a broken chain")
    return {"source": source, "episode": ctx.episode or Path(run).name, "events": chk.events, "head": chk.head}


def _require_hub():
    if HfApi is None:
        raise SystemExit("anchoring to Hugging Face needs huggingface_hub: pip install huggingface_hub")


def publish_hf(anchors: list[dict], repo: str, set_name: str) -> str:
    _require_hub()
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    body = json.dumps({a["episode"]: a for a in anchors}, indent=1, sort_keys=True)
    info = api.upload_file(path_or_fileobj=body.encode(), path_in_repo=f"anchors/{set_name}.json", repo_id=repo,
                           repo_type="dataset", commit_message=f"anchor {len(anchors)} ledger heads for {set_name}")
    return info.oid if hasattr(info, "oid") else str(info)


def fetch_hf(repo: str, set_name: str, episode: str) -> list[dict]:
    _require_hub()
    path = hf_hub_download(repo, f"anchors/{set_name}.json", repo_type="dataset")
    entry = json.loads(Path(path).read_text(encoding="utf-8")).get(episode)
    if entry is None:
        raise SystemExit(f"no anchor for {episode} in {repo} anchors/{set_name}.json")
    return [{**entry, "source": f"hf:{repo}"}]
