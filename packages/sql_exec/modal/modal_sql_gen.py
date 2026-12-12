"""Ministral-3-8B SQL sampling on Modal (base, or base + a LoRA adapter from the halo-runs volume).
    modal run modal_sql_gen.py --items train_items.jsonl --out out/train_samples.jsonl --n 8
    modal run modal_sql_gen.py --items items.jsonl --out out/eval_r1_s0.jsonl --n 8 --seed 0 --adapter checkpoints/sql_r1/checkpoint-100 --ifeval
Rows: id, greedy, samples[], n_tokens[], finish[]. With --ifeval also writes <out>.ifeval.json (541 prompts, T=0.6, 8,192 cap)."""

import json
import os
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.32.0", "datasets", "lm-eval[ifeval]==0.4.13")
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
app = modal.App("sqlkill-gen")
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
halo = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


@app.function(
    image=image,
    gpu="H200",
    timeout=4 * 3600,
    volumes={"/root/.cache/huggingface": cache, "/mnt/halo": halo},
    secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])],
)
def gen(items: list, n: int, seed: int, adapter: str, ifeval: bool, temp: float) -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415  (installed in the Modal image only)
    from vllm import LLM, SamplingParams  # noqa: PLC0415  (installed in the Modal image only)
    from vllm.lora.request import LoRARequest  # noqa: PLC0415  (installed in the Modal image only)

    path = snapshot_download(MODEL, ignore_patterns=["consolidated*", "params.json"])
    kw = {"enable_lora": True, "max_lora_rank": 64} if adapter else {}
    llm = LLM(
        model=path,
        max_model_len=32768,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0},
        **kw,
    )
    lora = LoRARequest("sql", 1, "/mnt/halo/" + adapter.lstrip("/")) if adapter else None
    msgs = [[{"role": "user", "content": i["prompt"]}] for i in items]
    g = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1024), lora_request=lora)
    s = llm.chat(
        msgs, SamplingParams(temperature=temp, top_p=0.95, n=n, max_tokens=1024, seed=seed), lora_request=lora
    )
    rows = [
        {
            "id": i["id"],
            "greedy": a.outputs[0].text,
            "samples": [o.text for o in b.outputs],
            "n_tokens": [len(o.token_ids) for o in b.outputs],
            "finish": [o.finish_reason for o in b.outputs],
            "prompt_tokens": len(a.prompt_token_ids),
        }
        for i, a, b in zip(items, g, s, strict=True)
    ]
    ifr = None
    if ifeval:
        from datasets import load_dataset  # noqa: PLC0415  (installed in the Modal image only)
        from lm_eval.tasks.ifeval.utils import process_results  # noqa: PLC0415  (installed in the Modal image only)

        ife = list(load_dataset("google/IFEval", split="train"))
        outs = llm.chat(
            [[{"role": "user", "content": r["prompt"]}] for r in ife],
            SamplingParams(temperature=0.6, top_p=0.95, max_tokens=8192, seed=seed),
            lora_request=lora,
        )
        ifr = []
        for r, o in zip(ife, outs, strict=True):
            res = process_results(r, [o.outputs[0].text])
            ifr.append(
                {
                    "key": r["key"],
                    "finish": o.outputs[0].finish_reason,
                    "strict": bool(res["prompt_level_strict_acc"]),
                    "loose": bool(res["prompt_level_loose_acc"]),
                }
            )
    return {"rows": rows, "ifeval": ifr}


@app.function(image=image, timeout=5 * 3600, volumes={"/mnt/halo": halo})
def gen_to_vol(items: list, name: str, n: int, seed: int, adapter: str, ifeval: bool, temp: float = 0.8):
    """Spawnable: runs gen on a GPU container and stores the result on the volume at evals/<name>.json (survives the PC)."""
    res = gen.remote(items, n, seed, adapter, ifeval, temp)
    os.makedirs("/mnt/halo/evals", exist_ok=True)
    Path(f"/mnt/halo/evals/{name}.json").write_text(json.dumps(res))
    halo.commit()
    return name


@app.local_entrypoint()
def main(items: str, out: str, n: int = 8, seed: int = 0, adapter: str = "", ifeval: bool = False, temp: float = 0.8):
    with open(items, encoding="utf8") as f:
        its = [json.loads(line) for line in f]
    res = gen.remote([{"id": i["id"], "prompt": i["prompt"]} for i in its], n, seed, adapter, ifeval, temp)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf8") as f:
        for r in res["rows"]:
            f.write(json.dumps(r) + "\n")
    toks = sorted(t for r in res["rows"] for t in r["n_tokens"])
    print(
        "rows",
        len(res["rows"]),
        "median tokens",
        toks[len(toks) // 2],
        "length cuts",
        sum(x == "length" for r in res["rows"] for x in r["finish"]),
    )
    if res["ifeval"]:
        Path(out.replace(".jsonl", ".ifeval.json")).write_text(json.dumps(res["ifeval"]), encoding="utf8")
        ife = res["ifeval"]
        print(
            "IFEval strict",
            100 * sum(x["strict"] for x in ife) / len(ife),
            "loose",
            100 * sum(x["loose"] for x in ife) / len(ife),
        )
