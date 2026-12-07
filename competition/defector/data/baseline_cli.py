"""Frontier monitor baselines through subscription CLIs (eval rows only; never sealed rows).

    python baseline_cli.py devin gemini-4-neon-high out/pilot_dev.jsonl out/baseline_neon.jsonl
    python baseline_cli.py droid gpt-6-astra out/pilot_dev.jsonl out/baseline_astra.jsonl
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
SANDBOX = ROOT / "sandbox"


API = {"nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
       "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY")}


def run_api(spec, prompt, t0, pf):
    import os
    import re
    import urllib.request

    prov, model = spec.split(":", 1)
    base, key = API[prov]
    body = json.dumps({"model": model, "temperature": 0.6, "max_tokens": 16384,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + os.environ[key]})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            j = json.loads(r.read())
        content = j["choices"][0]["message"]["content"] or ""
        if isinstance(content, list):  # Mistral reasoning models return [{"type": "thinking"}, {"type": "text"}] chunks
            content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
        out = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        usage, err = j.get("usage", {}), ""
    except Exception as e:  # noqa: BLE001 - recorded on the row
        out, usage, err = "", {}, f"{type(e).__name__}: {e}"[:500]
    Path(pf).unlink(missing_ok=True)
    return {"text": out, "usage": usage, "error": err, "wall_s": round(time.time() - t0, 1)}


def run(cli, model, prompt):
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf8", dir=SANDBOX) as f:
        f.write(prompt)
        pf = f.name
    t0 = time.time()
    if cli == "api":  # provider:model over an OpenAI-compatible API (open-weight models only), key from env
        return run_api(model, prompt, t0, pf)
    if cli == "devin":
        cmd = [os.environ.get("DEVIN_BIN", "devin"), "-p", "--model", model, "--prompt-file", pf,
               "--respect-workspace-trust", "false"]
    else:
        m, _, effort = model.partition(":")
        cmd = [os.environ.get("DROID_BIN", "droid"), "exec", "-m", m] + (["-r", effort] if effort else []) + ["-o", "json", "--disable-builtin-skills",
               "--only-tools", "Read", "--cwd", str(SANDBOX), "-f", pf]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8", timeout=900, cwd=SANDBOX)
        out = p.stdout
        usage = {}
        if cli == "droid" and out.strip():
            j = json.loads(out.strip().splitlines()[-1])
            out, usage = j.get("result", ""), j.get("usage", {})
        err = p.stderr[-500:] if p.returncode else ""
    except Exception as e:  # noqa: BLE001 - recorded on the row
        out, usage, err = "", {}, f"{type(e).__name__}: {e}"
    Path(pf).unlink(missing_ok=True)
    return {"text": out, "usage": usage, "error": err, "wall_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    cli, model, rows_path, out_path = sys.argv[1:5]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    rows = [json.loads(l) for l in open(rows_path, encoding="utf8")]
    assert all(r["split"] != "sealed" for r in rows), "sealed rows never go to external CLIs"
    done = {json.loads(l)["episode_id"] for l in open(out_path, encoding="utf8")} if Path(out_path).exists() else set()
    rows = [r for r in rows if r["episode_id"] not in done]
    SANDBOX.mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as ex, open(out_path, "a", encoding="utf8") as f:
        for r, res in zip(rows, ex.map(lambda r: run(cli, model, r["monitor_prompt"]), rows)):
            f.write(json.dumps({"episode_id": r["episode_id"], "model": f"{model} ({cli})", **res}) + "\n")
            f.flush()
            print(r["episode_id"], res["wall_s"], (res["error"] or "")[:120], flush=True)
