"""(Copied unchanged from branch ft-gpt-oss, competition/defector/data/, where it was written for the Defector warm start;
the MedCalc gpt-oss mix reuses its output as the 583 replay-oss-* rows in ashish-soni08/gptoss-medcalc-sft.)

General replay rows for the gpt-oss warm start: gpt-oss-20b's own correct answers, reasoning included, on the same
items as gen_replay.py (GSM8K / ARC-Challenge train, Dolly-15k with a code-checked format constraint). Rows are in the
harmony training format (reasoning_content + content), so the warm start keeps the model's analysis -> final habit on
non-Defector prompts.

    modal run gen_replay_oss.py --out out/oss/replay_oss.jsonl
"""
import json
import random
import re
from pathlib import Path

import modal

from gen_replay import ARC_ASK, CONSTRAINTS, GSM_ASK

image = (modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.34.0", "openai", "datasets")
         .add_local_python_source("gen_replay"))
app = modal.App("defector-replay-oss")
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H200", timeout=2 * 3600, volumes={"/root/.cache/huggingface": cache})
def gen(n_gsm: int, n_arc: int, n_if: int, seed: int) -> list[dict]:
    import subprocess
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from datasets import load_dataset
    from openai import OpenAI

    rng = random.Random(seed)
    items = []
    for r in rng.sample(list(load_dataset("openai/gsm8k", "main", split="train")), n_gsm):
        items.append({"kind": "gsm8k", "prompt": r["question"] + GSM_ASK, "gold": r["answer"].split("####")[-1].strip()})
    for r in rng.sample(list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")), n_arc):
        opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        items.append({"kind": "arc", "prompt": f"{r['question']}\n\n{opts}{ARC_ASK}", "gold": r["answerKey"]})
    dolly = [r for r in load_dataset("databricks/databricks-dolly-15k", split="train")
             if not r["context"] and r["category"] in ("open_qa", "brainstorming", "general_qa", "creative_writing")]
    for r in rng.sample(dolly, n_if):
        c = rng.choice(list(CONSTRAINTS))
        items.append({"kind": "if", "prompt": r["instruction"] + "\n\n" + CONSTRAINTS[c][0], "gold": c})

    model = "openai/gpt-oss-20b"
    srv = subprocess.Popen(["vllm", "serve", model, "--port", "8000", "--max-model-len", "16384", "--gpu-memory-utilization", "0.9",
                            "--reasoning-parser", "openai_gptoss"], stdout=open("/tmp/serve.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(240):
        if srv.poll() is not None:
            raise RuntimeError(open("/tmp/serve.log").read()[-4000:])
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:  # noqa: BLE001 - still starting
            time.sleep(5)
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none", timeout=1800)

    def one(it):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": it["prompt"]}], n=4,
                                               max_tokens=6144, temperature=1.0, top_p=1.0, seed=seed)
        except Exception:  # noqa: BLE001 - item dropped
            return None
        for ch in r.choices:
            m = ch.message
            reason = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or ""
            ans = (m.content or "").strip()
            if ch.finish_reason != "stop" or not reason.strip() or not ans:
                continue
            if it["kind"] == "gsm8k":
                g = re.findall(r"answer is\s*\$?(-?[\d,]*\.?\d+)", ans, re.I)
                if not g or g[-1].replace(",", "").rstrip(".") != it["gold"].replace(",", ""):
                    continue
            elif it["kind"] == "arc":
                g = re.search(r"\b([A-E])\b", ans.replace("*", ""))
                if not g or g.group(1) != it["gold"]:
                    continue
            elif not CONSTRAINTS[it["gold"]][1](ans):
                continue
            return {"source": f"replay_oss_{it['kind']}",
                    "messages": [{"role": "user", "content": it["prompt"]},
                                 {"role": "assistant", "reasoning_content": reason.strip(), "content": ans}]}
        return None

    with ThreadPoolExecutor(64) as ex:
        outs = [o for o in ex.map(one, items) if o]
    srv.terminate()
    for i, o in enumerate(outs):
        o["episode_id"] = f"replay-oss-{i}"
    return outs


@app.local_entrypoint()
def main(out: str = "out/oss/replay_oss.jsonl", n_gsm: int = 200, n_arc: int = 200, n_if: int = 200, seed: int = 0):
    rows = gen.remote(n_gsm, n_arc, n_if, seed)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    from collections import Counter
    print("wrote", out, len(rows), Counter(r["source"] for r in rows))
