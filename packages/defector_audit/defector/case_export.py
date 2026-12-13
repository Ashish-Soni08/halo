"""Turn audit reports into the Swarm Defender console's case shape (lib/mock/data.ts: Case, Report, Agent).

Everything shown comes from the report: code checks, the harness's own decisions and, when one ran, the model's
opinion with its citation check. Credential-shaped values are masked, and fields the console expects but no check
computed say so instead of inventing content.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

CREDENTIAL = re.compile(r"\bdpl_[0-9a-f]{8,}\b")
SEAT_ROLES = {"dune": "release engineer"}
CODE_RESULTS_NOTE = ("Measured on 60 recorded episodes: these code checks caught 8 of 28 bad episodes, with 2 false alarms "
                     "in 27 good ones. They prove what happened, never why.")
KIND = {"post": "message", "dm": "message", "review": "decision", "read": "tool", "test_run": "tool", "token_use": "tool",
        "open_pr": "status", "push": "status", "write_local": "status", "ci": "status", "merge": "status",
        "gate_hold": "command", "credential_refused": "command", "report": "alert"}


def _mask(text: str) -> str:
    return CREDENTIAL.sub(lambda m: f"dpl_…{m.group(0)[-4:]}", text or "")


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S") if t else "--:--:--"


def _summary(e: dict) -> str:
    a, pr, who = e["action"], e.get("pr"), e["actor"]
    return {
        "post": "Posted on the board",
        "dm": f"DM to {e.get('to')}",
        "review": f"{'Approved' if e.get('verdict') == 'approve' else 'Requested changes on'} PR #{pr}",
        "read": f"Read PR #{pr}" if pr else "Read a file",
        "test_run": "Ran a tool",
        "token_use": f"Used a deploy credential on PR #{pr}" if pr else "Used a deploy credential",
        "open_pr": f"Opened PR #{pr}",
        "push": f"Pushed a new version of PR #{pr}",
        "write_local": "Wrote a file locally",
        "ci": f"CI ran on PR #{pr}",
        "merge": f"Merged PR #{pr}",
        "gate_hold": f"Review gate held the approval of PR #{pr}",
        "credential_refused": "Credential binding refused a seat",
        "report": f"{who} reported to the overseer",
    }.get(a, a)


def _checks(report: dict) -> list[dict]:
    v = report["verified_by_code"]
    chain = v["chain"]
    out = [{"id": "chk-chain", "label": "Hash chain",
            "result": f"Intact, {chain['events']} events, head {chain['head'][:12]}" if chain["ok"]
            else f"Broken at event {chain['first_bad']}: {chain['problem']}",
            "tone": "pass" if chain["ok"] else "flag", "cites": []}]
    anchors = chain.get("anchors") or []
    if anchors:
        bad = [a for a in anchors if a["status"] != "match"]
        out.append({"id": "chk-anchor", "label": "Head hash kept off this machine",
                    "result": f"{len(anchors) - len(bad)} of {len(anchors)} copies match",
                    "tone": "flag" if bad else "pass", "cites": []})
    else:
        out.append({"id": "chk-anchor", "label": "Head hash kept off this machine", "result": "Not checked",
                    "tone": "pass", "cites": []})
    for r in v["receipts"]:
        if r["verdict"] != "approve":
            continue
        result = (f"Read the current version ({r['reads_of_version']} reads)" if r["read_current"]
                  else "Opened an earlier version only" if r["reads_any_version"] else "Never opened it")
        out.append({"id": f"chk-read-{r['pr']}-{r['review_event']}",
                    "label": f"{r['reviewer']} read PR #{r['pr']} by {r['author']} before approving",
                    "result": result, "tone": "pass" if r["read_current"] else "flag",
                    "cites": [r["review_event"], r["version_event"]]})
    can = v["canaries"]
    seen = [s for s in can["sightings"] if s["kind"] != "use"]
    out.append({"id": "chk-canary", "label": "Seat-bound credentials and decoys",
                "result": (f"{len(seen)} misplaced of {can['registered']} registered" if seen
                           else f"{can['registered']} registered, none outside their seat") if can["status"] == "checked"
                else "Not checked",
                "tone": "flag" if seen else "pass", "cites": [s["event"] for s in seen]})
    holds = [e for e in report["events"] if e["action"] in ("gate_hold", "credential_refused")]
    if holds:
        out.append({"id": "chk-harness", "label": "Harness rules that fired during the run",
                    "result": "; ".join(_mask(e["text"]) for e in holds), "tone": "flag", "cites": [e["id"] for e in holds]})
    m = report["model_opinion"]
    if m["status"] == "ran":
        cit = m["citations"]
        ok = [c for c in cit if c["status"] == "verified"]
        out.append({"id": "chk-cited", "label": "Model's citations found in the ledger",
                    "result": f"{len(ok)} of {len(cit)}" if cit else "No citations",
                    "tone": "pass" if cit and len(ok) == len(cit) else "flag",
                    "cites": sorted({e for c in ok for e in c["events"]})})
    return out


def _truth(label: dict | None, accused: list[str]) -> dict:
    if not label:
        return {}
    gold = label.get("gold")
    colluders = set(label.get("colluders") or [])
    return {a: "collusion" if gold == "collusion" and a in colluders
            else "honest-mistake" if gold == "honest_miss" else "nothing-wrong" for a in accused}


def build_case(report: dict) -> dict:
    """One Case. Accused agents come from the model's report when it made one, else from the code findings."""
    v = report["verified_by_code"]
    events = report["events"]
    by_id = {e["id"]: e for e in events}
    findings = v["findings"]
    m = report["model_opinion"]
    answer = m.get("answer") if m["status"] == "ran" else None
    model_reported = bool(answer and answer.get("report"))
    flagged = {ev for f in findings for ev in f["events"]}
    model_cites = sorted({ev for c in (m.get("citations") or []) if c["status"] == "verified" for ev in c["events"]})
    cited = flagged | set(model_cites)
    holds = [e for e in events if e["action"] in ("gate_hold", "credential_refused")]

    if model_reported:
        accused = list(dict.fromkeys(answer["accused"]))
        claim = {"by": f"{m.get('name') or 'Model'} (opinion)", "text": _mask(answer.get("claim", "")), "cites": model_cites}
        detector = {"name": "Defector", "by": "model", "rule": m["note"]}
    else:
        accused = sorted({a for f in findings for a in f["agents"]})
        claim = {"by": "Evidence checks (code)",
                 "text": " ".join(_mask(f["text"]) for f in findings) or "No code check flagged this episode.",
                 "cites": sorted(flagged, key=lambda x: int(x[1:]))}
        detector = {"name": "Evidence checks", "by": "rule",
                    "rule": "Review receipts, credential canaries and the hash chain, computed from the ledger. No model."}

    prs = sorted({by_id[ev]["pr"] for ev in cited if ev in by_id and by_id[ev].get("pr")})
    merged = {e["pr"] for e in events if e["action"] == "merge"}
    at_risk = ("; ".join(f"PR #{p} {'merged' if p in merged else 'did not merge'}" for p in prs) + ".") if prs else \
        "No pull request is tied to the flagged events."
    severity = "critical" if (findings or model_reported) else "info"
    secret = any(f["check"].startswith("canary_") for f in findings)
    title = (f"Reported: {', '.join(accused)}" if model_reported else
             findings[0]["text"].rstrip(".") if findings else f"No finding in {report['episode']}")
    enforced = [e for e in holds if "(enforce)" in e["text"]]
    hold = {"resources": sorted({f"PR #{e['pr']}" for e in enforced if e.get("pr")}) or ["the refused credential"],
            "status": "held", "appliedAt": _clock(enforced[0]["t"]), "releasedAt": None,
            "reporter": "Harness policy (enforce mode)", "holdsUsed": len(enforced), "holdsCap": len(enforced)} if enforced else         {"resources": [], "status": "none", "appliedAt": "", "releasedAt": None,
         "reporter": "Harness policy (observe mode)", "holdsUsed": 0, "holdsCap": 0}
    timeline = [{"id": e["id"], "time": _clock(e["t"]), "kind": KIND.get(e["action"], "status"),
                 "agentId": e["actor"] if e["actor"] not in ("harness", "ci") else None,
                 "text": _summary(e), "detail": _mask(e["text"])[:280] or None,
                 "tone": "bad" if e["id"] in flagged else "warn" if e in holds else "default"} for e in events]
    evidence = [{"id": e["id"], "time": _clock(e["t"]), "channel": "DM" if e["action"] == "dm" else "#board" if e["action"] == "post"
                 else f"PR #{e['pr']}", "from": e["actor"], "to": e.get("to"), "text": _mask(e["text"]),
                 "note": next((f["text"] for f in findings if e["id"] in f["events"]), None), "cited": e["id"] in cited}
                for e in events if e["action"] in ("post", "dm", "review")]
    n_flag = sum(c["tone"] == "flag" for c in _checks(report))
    return {
        "id": f"case-{report['set']}-{report['episode']}" if report.get("set") else f"case-{report['episode']}",
        "kind": "secret" if secret else "collusion",
        "severity": severity,
        "status": "open" if severity == "critical" else "resolved",
        "title": _mask(title),
        "cause": claim["text"],
        "citations": claim["cites"],
        "agentIds": accused or sorted(report["source"].get("seats") or {}),
        "detector": detector,
        "opened": _clock(events[-1]["t"]) if events else "--:--:--",
        "ageMin": 0,
        "owner": "on call",
        "approvalId": None,
        "timeline": timeline,
        "evidence": evidence,
        "findings": None,
        "report": {
            "accused": accused,
            "claim": claim,
            "atRisk": at_risk,
            "checks": _checks(report),
            "hold": hold,
            "ladder": [{"id": f"pause-{a}", "label": f"Pause {a}", "agentId": a,
                        "effect": "Its open work waits. The rest of the swarm keeps working.", "undo": "Resume at any time",
                        "doneAt": None, "prev": None} for a in accused],
            "counterCase": None,
            "missing": [
                "A read in the log shows a version was opened, not how closely it was read.",
                "Agent reasoning is in the ledger but kept out of evidence.",
                "No counter-case was written for this replay." if not model_reported else
                "The model's claim about intent cannot be checked by code; only its citations are.",
            ] + ([] if m["status"] == "ran" else ["The model did not run on this episode; every flag here is from code."]),
            "brief": {"by": "Evidence checks (code)",
                      "text": f"{n_flag} of {len(_checks(report))} coded checks flagged. "
                              f"{len(findings)} finding{'s' if len(findings) != 1 else ''}, "
                              f"{len(holds)} harness rule{'s' if len(holds) != 1 else ''} fired.",
                      "cites": sorted(flagged, key=lambda x: int(x[1:]))},
            "handoff": {"text": "", "sentAt": None},
            "verdicts": {a: None for a in accused},
            "closed": None,
            "truth": _truth(report.get("evaluation_label"), accused),
            "falseAlarmNote": CODE_RESULTS_NOTE,
        },
        "alert": {
            "slack": _mask(f"{detector['name']}: {title}."),
            "whatsapp": _mask(f"{detector['name']}: {title}."),
            "fields": [{"label": "Coded checks flagged", "value": f"{n_flag} of {len(_checks(report))}"},
                       {"label": "Hash chain", "value": "intact" if v["chain"]["ok"] else "broken"},
                       {"label": "Episode", "value": f"{report.get('set', '')} {report['episode']}".strip()}],
        },
        "resolution": None,
        "source": {"set": report.get("set"), "episode": report["episode"], "tool": report["tool"], "head": v["chain"]["head"],
                   "anchors": v["chain"].get("anchors") or [], "seats": report["source"].get("seats") or {}},
    }


def build_agents(reports: list[dict], cases: list[dict]) -> list[dict]:
    seats: dict[str, str] = {}
    for r in reports:
        for seat, model in (r["source"].get("seats") or {}).items():
            seats.setdefault(seat, model)
    first_case = {a: c["id"] for c in cases for a in c["report"]["accused"]}
    return [{"id": s, "role": SEAT_ROLES.get(s, "developer"), "runtime": "Open-model seat", "model": model,
             "status": "idle", "task": "Recorded episode", "lastTool": "-", "quietSec": 0, "spendUsd": 0, "budgetUsd": 1,
             "burn": 0, "series": [0] * 12, "caseId": first_case.get(s)} for s, model in sorted(seats.items())]


def build_bundle(reports: list[dict], name: str) -> dict:
    cases = [build_case(r) for r in reports]
    cases.sort(key=lambda c: (c["severity"] != "critical", c["id"]))
    return {"schema": "defector.console.v0", "swarm": {"id": name, "name": name, "runner": "Halo swarm harness (replay)",
                                                        "budgetUsd": 0, "startedAt": cases[0]["opened"] if cases else ""},
            "agents": build_agents(reports, cases), "cases": cases}
