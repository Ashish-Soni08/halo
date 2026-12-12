"""Linkup Rewind leak audit for the ScriptDiff test campaigns.

Sends only package names, versions and dates to Linkup. Reads the eval split's metadata (never its diffs).
For each sampled test hijack it searches the web as of the day before its campaign was first seen (clean arm)
and as of a late day (leaky control), and flags results that mention the package next to attack words.
Then it dates each campaign's first public mention by binary search over asOf.

python linkup_leak_audit.py OUT_DIR [--probe]   (needs LINKUP_REWIND_API_KEY for uncached queries)
Every response is cached in OUT_DIR/cache.jsonl keyed by (q, asOf); a rerun reuses the cache and never refetches.
"""

import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from huggingface_hub import hf_hub_download

URL = "https://api.linkup.so/v1/rewind/search"
LATE = "2026-12-06"
ATTACK = re.compile(
    r"malicious|malware|compromis|hijack|backdoor|\bworm\b|shai[- ]?hulud|supply[- ]chain attack|"
    r"credential[- ]steal|stealer|infostealer|trojan|protestware|exfiltrat|account takeover|"
    r"typosquat|poisoned|tampered",
    re.I,
)



def eval_metadata(dataset: str = "ashish-soni08/scriptdiff-triage", revision: str = "v0.2.0") -> list[dict]:
    path = hf_hub_download(dataset, "data/eval.jsonl", repo_type="dataset", revision=revision)
    keep = ("id", "source", "package", "new_version", "date", "campaign")
    return [{k: json.loads(line)[k] for k in keep} for line in Path(path).read_text(encoding="utf8").splitlines()]


class Rewind:
    def __init__(self, out: Path):
        self.path = out / "cache.jsonl"
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                self.cache[(r["q"], r["asOf"])] = r
        self.calls = 0

    def search(self, q: str, as_of: str, keep_content: bool) -> dict:
        if (q, as_of) in self.cache:
            return self.cache[(q, as_of)]
        body = json.dumps({"q": q, "asOf": as_of}).encode()
        for attempt in range(5):
            req = urllib.request.Request(
                URL,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + os.environ["LINKUP_REWIND_API_KEY"],
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 4:
                    time.sleep(2**attempt * 3)
                    continue
                raw = json.dumps({"error": e.code, "results": []}).encode()
                break
        self.calls += 1
        j = json.loads(raw)
        res = []
        for x in j.get("results", []):
            text = x.get("content") or ""
            res.append(
                {
                    "url": x.get("url"),
                    "name": x.get("name"),
                    "validFrom": x.get("validFrom"),
                    "validTo": x.get("validTo"),
                    "chars": len(text),
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "content": text[:4000] if keep_content else None,
                    "_full": text,
                }
            )
        rec = {
            "q": q,
            "asOf": as_of,
            "returnedAsOf": j.get("asOf"),
            "error": j.get("error"),
            "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "results": res,
        }
        stored = {**rec, "results": [{k: v for k, v in x.items() if k != "_full"} for x in res]}
        with self.path.open("a", encoding="utf8") as f:
            f.write(json.dumps(stored) + "\n")
        self.cache[(q, as_of)] = rec
        time.sleep(0.3)
        return rec


def flags(rec: dict, pkg: str, ver: str) -> list[dict]:
    """Per result: does it name the package next to an attack word, and does it also give the version?"""
    out = []
    pkg_l = pkg.lower()
    bare = pkg_l.split("/")[-1]
    for x in rec["results"]:
        text = x.get("_full") or x.get("content") or ""
        low = text.lower()
        has_pkg = pkg_l in low or (len(bare) > 5 and bare in low)
        m = ATTACK.search(text)
        near = False
        snip = ""
        if has_pkg and m:
            for hit in ATTACK.finditer(text):
                window = low[max(0, hit.start() - 400) : hit.end() + 400]
                if pkg_l in window or (len(bare) > 5 and bare in window):
                    near = True
                    snip = re.sub(r"\s+", " ", text[max(0, hit.start() - 120) : hit.end() + 120])
                    break
        out.append(
            {
                "url": x["url"],
                "name": x["name"],
                "validFrom": x["validFrom"],
                "pkg": has_pkg,
                "attack_near_pkg": near,
                "version": ver in text,
                "after_asOf": (x["validFrom"] or "") > rec["asOf"],
                "snippet": snip[:300],
            }
        )
    return out


def level(fl: list[dict]) -> str:
    if any(f["attack_near_pkg"] and f["version"] for f in fl):
        return "strong"
    if any(f["attack_near_pkg"] for f in fl):
        return "weak"
    return "none"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = eval_metadata()
    hij = [r for r in rows if r["source"] == "hijack"]
    camp = defaultdict(list)
    for r in hij:
        camp[r["campaign"]].append(r)
    rw = Rewind(out)
    if "--probe" in sys.argv:
        r = hij[0]
        rec = rw.search(f"{r['package']} {r['new_version']}", LATE, keep_content=False)
        print("probe results:", len(rec["results"]), "error:", rec["error"], "returnedAsOf:", rec["returnedAsOf"])
        return

    rng = random.Random(0)
    sample = []
    for _campaign, rs in sorted(camp.items()):
        seen, picks = set(), []
        for r in rng.sample(rs, len(rs)):
            if r["package"] not in seen:
                seen.add(r["package"])
                picks.append(r)
            if len(picks) == 3:
                break
        sample += picks
    first_seen = {c: min(r["date"] for r in rs) for c, rs in camp.items()}

    audit = []
    for r in sample:
        clean = (date.fromisoformat(first_seen[r["campaign"]]) - timedelta(days=1)).isoformat()
        for qname, q in (
            ("name_version", f"{r['package']} {r['new_version']}"),
            ("name_npm", f"{r['package']} npm package"),
        ):
            for arm, as_of in (("clean", clean), ("late", LATE)):
                rec = rw.search(q, as_of, keep_content=(arm == "clean"))
                fl = flags(rec, r["package"], r["new_version"])
                audit.append(
                    {
                        "id": r["id"],
                        "campaign": r["campaign"],
                        "package": r["package"],
                        "version": r["new_version"],
                        "arm": arm,
                        "asOf": as_of,
                        "query": qname,
                        "results": len(fl),
                        "error": rec["error"],
                        "level": level(fl),
                        "after_asOf": sum(f["after_asOf"] for f in fl),
                        "hits": [f for f in fl if f["attack_near_pkg"]],
                    }
                )
        print(r["campaign"], r["package"], "calls", rw.calls, flush=True)
    (out / "audit.jsonl").write_text("".join(json.dumps(a) + "\n" for a in audit), encoding="utf8")

    # first public mention: binary search over asOf with a representative item per campaign
    dating = {}
    for c, rs in sorted(camp.items()):
        r = sorted(rs, key=lambda x: x["date"])[0]
        q = f"{r['package']} {r['new_version']} malicious"

        def mentioned(d, q=q, r=r):
            rec = rw.search(q, d.isoformat(), keep_content=False)
            return level(flags(rec, r["package"], r["new_version"])) == "strong"

        lo = date.fromisoformat(first_seen[c]) - timedelta(days=1)
        hi = date.fromisoformat(LATE)
        lo_hit, hi_hit = mentioned(lo), mentioned(hi)
        if lo_hit or not hi_hit:
            dating[c] = {
                "item": r["id"],
                "package": r["package"],
                "version": r["new_version"],
                "first_seen": first_seen[c],
                "mention_at_clean_day": lo_hit,
                "mention_at_late_day": hi_hit,
                "first_mention": None,
            }
            continue
        while (hi - lo).days > 1:  # invariant: no mention at lo, mention at hi
            mid = lo + (hi - lo) / 2
            if mentioned(mid):
                hi = mid
            else:
                lo = mid
        dating[c] = {
            "item": r["id"],
            "package": r["package"],
            "version": r["new_version"],
            "first_seen": first_seen[c],
            "mention_at_clean_day": False,
            "mention_at_late_day": True,
            "first_mention": hi.isoformat(),
            "days_after_first_seen": (hi - date.fromisoformat(first_seen[c])).days,
        }
        print("dated", c, dating[c]["first_mention"], "calls", rw.calls, flush=True)
    (out / "dating.json").write_text(json.dumps(dating, indent=1), encoding="utf8")
    print("total new calls", rw.calls)


if __name__ == "__main__":
    main()
