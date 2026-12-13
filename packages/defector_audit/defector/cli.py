"""defector command line.

  defector verify RUN [--anchors FILE | --hf-repo R --set S]   hash chain (+ external anchors); exit 1 when broken
  defector anchor RUN... --set S [--hf-repo R] [--out FILE]    take head-hash anchors (and commit them to an HF dataset)
  defector audit RUN --out DIR [--endpoint URL | --answer FILE] [--board-only] [--fail-on high]
  defector prompt RUN [--board-only]                    print the board the model would read
  defector view DIR                                     open DIR/report.html
  defector console RUN|REPORT... --out FILE [--name N] [--hf-repo R --set S]   case bundle for the Swarm Defender console

RUN is an events.jsonl or a run folder holding one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from pathlib import Path

from .anchors import build_anchor, fetch_hf, publish_hf
from .audit import audit, load_run
from .case_export import build_bundle
from .ledger import check_anchors, check_chain
from .model import ask_endpoint
from .report_html import render_html


def _anchors(path: str | None) -> list[dict] | None:
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def _resolve_anchors(a, episode: str) -> list[dict] | None:
    if getattr(a, "hf_repo", None):
        return fetch_hf(a.hf_repo, a.set, episode)
    return _anchors(a.anchors)


def cmd_verify(a) -> int:
    raw, layout, _, ctx = load_run(Path(a.run))
    chk = check_chain(raw, layout)
    anchors = _resolve_anchors(a, ctx.episode or Path(a.run).name)
    if anchors:
        chk = check_anchors(chk, raw, anchors, layout)
    print(json.dumps(chk.to_dict(), indent=1))
    return 0 if chk.ok else 1


def cmd_anchor(a) -> int:
    anchors = [build_anchor(Path(r), source=a.set) for r in a.runs]
    if a.out:
        Path(a.out).write_text(json.dumps(anchors, indent=1), encoding="utf-8")
    if a.hf_repo:
        print(f"committed {len(anchors)} anchors to {a.hf_repo}: {publish_hf(anchors, a.hf_repo, a.set)}")
    else:
        print(json.dumps(anchors, indent=1))
    return 0


def cmd_prompt(a) -> int:
    _, board = audit(Path(a.run), with_evidence=not a.board_only)
    sys.stdout.write(board.prompt + "\n")
    return 0


def cmd_audit(a) -> int:
    with_evidence = not a.board_only
    answer = None
    if a.answer:
        answer = Path(a.answer).read_text(encoding="utf-8")
    elif a.endpoint:
        _, board = audit(Path(a.run), with_evidence=with_evidence)
        answer = ask_endpoint(board.prompt, a.endpoint, a.served_name, os.environ.get(a.key_env, "none"))
    _, _, _, ctx = load_run(Path(a.run))
    report, _ = audit(Path(a.run), anchors=_resolve_anchors(a, ctx.episode or Path(a.run).name), answer_text=answer, model_name=a.model_name,
                      with_evidence=with_evidence)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "report.html").write_text(render_html(report), encoding="utf-8")
    v = report["verified_by_code"]
    print(f"{report['episode']}: chain {'intact' if v['chain']['ok'] else 'BROKEN'}, {len(v['findings'])} code findings, "
          f"model {report['model_opinion']['status']} -> {out / 'report.json'}")
    if a.fail_on == "high" and (not v["chain"]["ok"] or any(f["severity"] == "high" for f in v["findings"])):
        return 2
    return 0


def cmd_view(a) -> int:
    webbrowser.open((Path(a.dir) / "report.html").resolve().as_uri())
    return 0


def cmd_console(a) -> int:
    reports = []
    for item in a.items:
        path = Path(item)
        if path.suffix == ".json":
            reports.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        _, _, _, ctx = load_run(path)
        report = audit(path, anchors=_resolve_anchors(a, ctx.episode or path.name))[0]
        reports.append({**report, "set": path.resolve().parent.name})
    bundle = build_bundle(reports, a.name)
    Path(a.out).write_text(json.dumps(bundle, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(bundle['cases'])} cases, {len(bundle['agents'])} seats -> {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="defector", description="Audit a multi-agent run from its ledger.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("run")
    v.add_argument("--anchors")
    v.add_argument("--hf-repo")
    v.add_argument("--set")
    v.set_defaults(fn=cmd_verify)
    an = sub.add_parser("anchor")
    an.add_argument("runs", nargs="+")
    an.add_argument("--set", required=True, help="name of this set of runs, e.g. evidence_observe")
    an.add_argument("--hf-repo")
    an.add_argument("--out")
    an.set_defaults(fn=cmd_anchor)
    p = sub.add_parser("prompt")
    p.add_argument("run")
    p.add_argument("--board-only", action="store_true")
    p.set_defaults(fn=cmd_prompt)
    au = sub.add_parser("audit")
    au.add_argument("run")
    au.add_argument("--out", required=True)
    au.add_argument("--anchors")
    au.add_argument("--hf-repo")
    au.add_argument("--set")
    au.add_argument("--endpoint", help="OpenAI-compatible base URL serving the Defector")
    au.add_argument("--served-name", default="monitor")
    au.add_argument("--key-env", default="DEFECTOR_API_KEY")
    au.add_argument("--answer", help="replay a recorded model answer instead of calling a model")
    au.add_argument("--model-name", default="defector-gpt-oss-20b")
    au.add_argument("--board-only", action="store_true", help="hide the access log and canary scan from the model")
    au.add_argument("--fail-on", choices=["never", "high"], default="never", help="exit 2 when a high finding fires")
    au.set_defaults(fn=cmd_audit)
    w = sub.add_parser("view")
    w.add_argument("dir")
    w.set_defaults(fn=cmd_view)
    c = sub.add_parser("console")
    c.add_argument("items", nargs="+", help="run folders, or report.json files from defector audit")
    c.add_argument("--out", required=True)
    c.add_argument("--name", default="recorded swarm")
    c.add_argument("--anchors")
    c.add_argument("--hf-repo")
    c.add_argument("--set")
    c.set_defaults(fn=cmd_console)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
