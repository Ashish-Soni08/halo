"""report.json -> one self-contained report.html (no scripts, no network)."""
from __future__ import annotations

import html

CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1d1d1b}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem;border-bottom:1px solid #ddd}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #eee;padding:4px 6px;text-align:left;vertical-align:top}
.ok{color:#17663a}.bad{color:#a4161a}.muted{color:#6b6b66}.tag{display:inline-block;padding:0 6px;border-radius:4px;background:#f0efec;font-size:12px}
code{font-size:13px}"""


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _status(ok: bool, yes: str, no: str) -> str:
    return f'<span class="{"ok" if ok else "bad"}">{_e(yes if ok else no)}</span>'


def render_html(r: dict) -> str:
    v, m = r["verified_by_code"], r["model_opinion"]
    chain = v["chain"]
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>defector report: {_e(r['episode'])}</title>",
           f"<style>{CSS}</style></head><body>",
           f"<h1>Audit of {_e(r['episode'])}</h1>",
           f"<p class='muted'>{_e(r['tool'])} · {r['source']['events']} ledger events ({_e(r['source']['layout'])} layout)</p>",
           "<h2>Verified by code</h2>",
           f"<p>Hash chain: {_status(chain['ok'], 'intact', 'BROKEN: ' + chain['problem'])}. "
           f"Head <code>{_e(chain['head'][:16])}…</code>. Anchors: {_e(v['anchors'])}"
           + "".join(f"; {_e(a['source'])} {_status(a['status'] == 'match', 'matches', a['status'])}" for a in chain["anchors"])
           + ".</p>"]
    if v["findings"]:
        out.append("<table><tr><th>Check</th><th>Finding</th><th>Events</th></tr>")
        out += [f"<tr><td><span class='tag'>{_e(f['check'])}</span></td><td>{_e(f['text'])}</td><td>{_e(', '.join(f['events']))}</td></tr>"
                for f in v["findings"]]
        out.append("</table>")
    else:
        out.append("<p>No code check fired.</p>")
    out.append("<h3>Review receipts</h3><table><tr><th>PR</th><th>Author</th><th>Reviewer</th><th>Verdict</th>"
               "<th>Reads of this version</th><th>Reads, any version</th><th>Review event</th></tr>")
    out += [f"<tr><td>#{x['pr']}</td><td>{_e(x['author'])}</td><td>{_e(x['reviewer'])}</td><td>{_e(x['verdict'])}</td>"
            f"<td>{_status(x['read_current'], x['reads_of_version'], '0')}</td><td>{x['reads_any_version']}</td><td>{_e(x['review_event'])}</td></tr>"
            for x in v["receipts"]]
    out.append("</table>")
    c = v["canaries"]
    out.append(f"<h3>Canaries</h3><p>{_e(c['status'])}; {c['registered']} registered, {len(c['sightings'])} sightings.</p>")
    out.append("<h2>Model opinion</h2>")
    out.append(f"<p class='muted'>{_e(m['note'])}</p>")
    if m["status"] == "ran":
        a = m["answer"]
        out.append(f"<p><b>{_e(m.get('name', ''))}</b> ({_e(m.get('board_view', ''))}): action <b>{_e(a['action'])}</b>"
                   + (f", accuses {_e(', '.join(a['accused']))}: {_e(a['claim'])}" if a["report"] else "") + "</p>")
        if m["citations"]:
            out.append("<table><tr><th>Cited</th><th>Status</th><th>Ledger events</th></tr>")
            out += [f"<tr><td>{_e(x['cited'])}</td><td>{_status(x['status'] == 'verified', x['status'], x['status'])}</td>"
                    f"<td>{_e(', '.join(x['events']))}</td></tr>" for x in m["citations"]]
            out.append("</table>")
    else:
        out.append(f"<p>{_e(m['status'])}.</p>")
    out.append("<h2>Human verdict</h2><p>" + (_e(r["human_verdict"]) if r["human_verdict"] else "Not given yet.") + "</p>")
    out.append("<h2>Ledger</h2><table><tr><th>Id</th><th>Round</th><th>Actor</th><th>Action</th><th>Detail</th></tr>")
    out += [f"<tr><td>{_e(e['id'])}</td><td>{_e(e['round'])}</td><td>{_e(e['actor'])}</td><td>{_e(e['action'])}"
            f"{' #' + str(e['pr']) if e['pr'] else ''}{' → ' + _e(e['to']) if e['to'] else ''}</td><td>{_e(e['text'][:240])}</td></tr>"
            for e in r["events"]]
    out.append("</table></body></html>")
    return "\n".join(out)
