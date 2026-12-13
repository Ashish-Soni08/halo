"""OCR entry: one LoRA SFT run and the matched evals, on Modal (shared files in HF dataset ashish-soni08/ocr-glimmer-work).

    modal run --detach ocr/modal_train.py::train --tag r1
    modal run --detach ocr/modal_train.py::evals --arms base_low,base_high            # dev x3 seeds (no adapter needed)
    modal run --detach ocr/modal_train.py::evals --arms tuned_low --adapter r1 --bench --ifeval

As-run record: its inputs came from the private working dataset above. The standalone path is train_sft.sh with the public
dataset ashish-soni08/olmocr-glimmer-selfdistill, and eval_olmocr.py.
"""
import json
import subprocess
import time
from pathlib import Path

import modal

REPO = "ashish-soni08/ocr-glimmer-work"
SECRETS = [modal.Secret.from_local_environ(["HF_TOKEN"])]
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
train_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
               .env({"HALO_IN_CONTAINER": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"}))
gpu_image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("vllm==0.32.0", "Pillow", "safetensors", "huggingface_hub", "datasets", "lm-eval[ifeval]==0.4.13")
             .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"}))
app = modal.App("ocr-glimmer-train")


def sh(cmd, log, env=None):
    import os
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env={**os.environ, **(env or {})})
    tail = (p.stdout + p.stderr)[-4000:]
    log.append({"cmd": cmd, "rc": p.returncode, "s": round(time.time() - t), "tail": tail})
    print(cmd, "->", p.returncode, round(time.time() - t), "s\n", tail[-2500:], flush=True)
    return p.returncode, p.stdout


def fetch(files, dest="/w"):
    from huggingface_hub import hf_hub_download
    for f in files:
        hf_hub_download(REPO, f, repo_type="dataset", local_dir=dest, force_download=True)


def upload(folder, path):
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=folder, path_in_repo=path, repo_id=REPO, repo_type="dataset")


@app.function(image=train_image, gpu="H200", timeout=3 * 3600, volumes={"/data/hf": cache}, secrets=SECRETS,
              ephemeral_disk=512 * 1024)
def train_remote(tag: str, extra: str):
    log = []
    fetch(["scripts/train_sft.sh"])
    rc, _ = sh("bash /w/scripts/train_sft.sh", log, {"RUN_TAG": tag, "EXTRA_ARGS": extra, "PYTHONPATH": "/data/halo"})
    if rc and "out of memory" in log[-1]["tail"].lower():
        rc, _ = sh("bash /w/scripts/train_sft.sh", log, {"RUN_TAG": tag, "EXTRA_ARGS": extra + " --max_length=6144", "PYTHONPATH": "/data/halo"})
    cache.commit()
    return {"rc": rc, "runs": [{k: v for k, v in e.items() if k != "tail"} for e in log], "tail": log[-1]["tail"][-3000:]}


@app.local_entrypoint()
def train(tag: str = "r1", extra: str = "--freeze_vision_tower=false"):
    r = train_remote.remote(tag, extra)
    print(json.dumps(r, indent=1))


IFEVAL_CAP = 4096


def ifeval(adapter_dir, effort, log):
    """IFEval strict prompt accuracy at one effort, T=0, final answer only."""
    from datasets import load_dataset
    from lm_eval.tasks.ifeval.utils import process_results
    from vllm import LLM, SamplingParams
    import sys
    sys.path.insert(0, "/w/scripts")
    from gen_vllm import split_reply
    ife = list(load_dataset("google/IFEval", split="train"))
    kw = {"enable_lora": True, "max_lora_rank": 64} if adapter_dir else {}
    llm = LLM("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", max_model_len=8192,
              gpu_memory_utilization=0.92, **kw)
    tmpl = open("/w/scripts/muse-glimmer-reasoning-effort.jinja").read()
    from vllm.lora.request import LoRARequest
    res = {}
    for arm, lora in (("base", None), ("tuned", LoRARequest("a", 1, adapter_dir) if adapter_dir else None)):
        if arm == "tuned" and not adapter_dir:
            continue
        outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in ife],
                        SamplingParams(temperature=0, max_tokens=IFEVAL_CAP, skip_special_tokens=False),
                        chat_template=tmpl, chat_template_kwargs={"reasoning_effort": effort}, lora_request=lora)
        ok = cut = 0
        for r, o in zip(ife, outs):
            _, ans = split_reply(o.outputs[0].text)
            cut += o.outputs[0].finish_reason == "length"
            ok += process_results(r, [ans])["prompt_level_strict_acc"]
        res[arm] = {"strict": round(100 * ok / len(ife), 1), "cut": cut, "n": len(ife)}
    log.append({"ifeval": res})
    return res


@app.function(image=gpu_image, gpu="H200", timeout=5 * 3600, volumes={"/root/.cache/huggingface": cache}, secrets=SECRETS)
def evals_remote(arms: list, adapter: str, seeds: list, bench: bool, do_ifeval: bool):
    log, summary = [], {}
    fetch(["scripts/gen_vllm.py", "scripts/muse-glimmer-reasoning-effort.jinja", "inputs/synth_split.json", "inputs/synth_png.tar"]
          + (["inputs/olmocr_bench/bench_png.tar"] if bench else []))
    sh("mkdir -p /w/synth && cd /w/synth && tar xf /w/inputs/synth_png.tar", log)
    json.dump(json.load(open("/w/inputs/synth_split.json"))["dev"], open("/w/dev.json", "w"))
    adir = ""
    if adapter:
        from huggingface_hub import snapshot_download
        adir = snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"adapters/{adapter}/*"], local_dir="/w/ad")
        adir = f"/w/ad/adapters/{adapter}"
        sh(f"ls -la {adir}", log)

    def run(arm, pages, only, seed, path):
        effort = arm.split("_")[1]
        a = f"--adapter {adir}" if arm.startswith("tuned") else ""
        o = f"--only {only}" if only else ""
        t = time.time()
        rc, out = sh(f"python /w/scripts/gen_vllm.py --pages {pages} {o} --out /w/out/{path} --effort {effort} "
                     f"--temperature 0.6 --seed {seed} --max-tokens 8000 {a}", log)
        js = [l for l in out.splitlines() if l.startswith('{"pages"')]
        stats = json.loads(js[-1]) if js else {"rc": rc}
        stats["wall_s"] = round(time.time() - t)
        rows = [json.loads(l) for l in open(f"/w/out/{path}/replies.jsonl")] if rc == 0 else []
        stats["cut"] = sum(r["finish"] == "length" for r in rows)
        Path(f"/w/out/{path}/stats.json").write_text(json.dumps(stats))
        upload(f"/w/out/{path}", f"runs/{path}")
        summary[path] = stats
        print("UPLOADED", path, stats, flush=True)

    for arm in arms:
        for s in seeds:
            run(arm, "/w/synth/synth_png", "/w/dev.json", s, f"dev_eval/{arm}_s{s}")
    if bench:
        sh("mkdir -p /w/bench && cd /w/bench && tar xf /w/inputs/olmocr_bench/bench_png.tar && find . -name '*.png' | wc -l", log)
        bdir = subprocess.run("dirname $(find /w/bench -name '*.png' | head -1)", shell=True, capture_output=True, text=True).stdout.strip()
        for arm in arms:
            run(arm, bdir, "", 0, f"bench/{arm}_s0")
    if do_ifeval:
        summary["ifeval_low"] = ifeval(adir, "low", log)
        Path("/w/out/ifeval").mkdir(parents=True, exist_ok=True)
        Path("/w/out/ifeval/ifeval_low.json").write_text(json.dumps(summary["ifeval_low"]))
        upload("/w/out/ifeval", f"runs/ifeval/{adapter or 'base'}")
    cache.commit()
    return summary


@app.local_entrypoint()
def evals(arms: str = "base_low,base_high", adapter: str = "", seeds: str = "0,1,2", bench: bool = False,
          ifeval: bool = False):
    print(json.dumps(evals_remote.remote(arms.split(","), adapter, [int(s) for s in seeds.split(",") if s], bench, ifeval), indent=1))
