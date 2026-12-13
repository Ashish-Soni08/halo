"""Stages 1-2 of the OCR entry on Modal, using the shared scripts in the private HF dataset ashish-soni08/ocr-glimmer-work.

    modal run ocr/modal_stage.py::stage1                  # kill pages: base low, base high, dummy LoRA low; uploads runs/stage1/
    modal run ocr/modal_stage.py::score --run stage1      # olmocr unit tests on those replies (CPU)
    modal run --detach ocr/modal_stage.py::stage2 --effort low   # all synthmix pages, n=4, T=0.7; uploads runs/sample4/

As-run record: its inputs came from the private working dataset above. The standalone path is train_sft.sh with the public
dataset ashish-soni08/olmocr-glimmer-selfdistill, and eval_olmocr.py.
"""
import json
import subprocess
import time
from pathlib import Path

import modal

REPO = "ashish-soni08/ocr-glimmer-work"
gpu_image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("vllm==0.32.0", "Pillow", "safetensors", "huggingface_hub", "datasets")
             .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"}))
cpu_image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("olmocr[bench]==0.4.27", "huggingface_hub")
             .run_commands("playwright install --with-deps chromium"))
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("ocr-glimmer-stage")
SECRETS = [modal.Secret.from_local_environ(["HF_TOKEN"])]


def sh(cmd, log):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    tail = (p.stdout + p.stderr)[-3000:]
    log.append({"cmd": cmd, "rc": p.returncode, "s": round(time.time() - t), "tail": tail})
    print(cmd, "->", p.returncode, round(time.time() - t), "s\n", tail[-1500:], flush=True)
    return p.returncode


def fetch(files, dest="/w"):
    from huggingface_hub import hf_hub_download
    for f in files:
        hf_hub_download(REPO, f, repo_type="dataset", local_dir=dest)


def upload(folder, path):
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=folder, path_in_repo=path, repo_id=REPO, repo_type="dataset")


SCRIPTS = ["scripts/gen_vllm.py", "scripts/make_dummy_lora.py", "scripts/muse-glimmer-reasoning-effort.jinja"]


@app.function(image=gpu_image, gpu="H200", timeout=3 * 3600, volumes={"/root/.cache/huggingface": cache}, secrets=SECRETS)
def stage1_remote():
    log = []
    fetch(SCRIPTS + ["inputs/killtest.tgz"])
    sh("cd /w && tar xzf inputs/killtest.tgz && ls data/png | wc -l", log)
    g = "python /w/scripts/gen_vllm.py --pages /w/data/png --temperature 0"
    sh(f"{g} --effort low --out /w/out/base_low", log)
    sh(f"{g} --effort high --out /w/out/base_high", log)
    sh("python /w/scripts/make_dummy_lora.py /w/dummy", log)
    sh(f"{g} --effort low --adapter /w/dummy --out /w/out/dummy_low", log)
    Path("/w/out/log.json").write_text(json.dumps(log, indent=1))
    upload("/w/out", "runs/stage1")
    cache.commit()
    return [{k: v for k, v in e.items() if k != "tail"} | {"last": e["tail"][-300:]} for e in log]


@app.local_entrypoint()
def stage1():
    print(json.dumps(stage1_remote.remote(), indent=1))


@app.function(image=gpu_image, gpu="H200", timeout=8 * 3600, volumes={"/root/.cache/huggingface": cache}, secrets=SECRETS)
def stage2_remote(effort: str, n: int, temp: float, seed: int, n_general: int):
    log = []
    fetch(SCRIPTS + ["scripts/gen_text.py", "inputs/synth_png.tar"])
    sh("mkdir -p /w/synth && cd /w/synth && tar xf /w/inputs/synth_png.tar && find . -name '*.png' | head -3 && find . -name '*.png' | wc -l", log)
    pngdir = subprocess.run("dirname $(find /w/synth -name '*.png' | head -1)", shell=True, capture_output=True, text=True).stdout.strip()
    rc = sh(f"python /w/scripts/gen_vllm.py --pages {pngdir} --n {n} --temperature {temp} --effort {effort} --seed {seed} "
            f"--out /w/out/sample4", log)
    Path("/w/out/sample4/log.json").write_text(json.dumps(log, indent=1))
    upload("/w/out/sample4", "runs/sample4")
    print("UPLOADED sample4", flush=True)
    rc2 = sh(f"cd /w/scripts && python gen_text.py --out /w/out/general --n {n_general} --effort {effort}", log)
    Path("/w/out/general/log.json").write_text(json.dumps(log, indent=1))
    upload("/w/out/general", "runs/general")
    print("UPLOADED general", flush=True)
    cache.commit()
    return {"rc": rc, "rc_general": rc2, "log": [{k: v for k, v in e.items() if k != "tail"} | {"last": e["tail"][-300:]} for e in log]}


@app.local_entrypoint()
def stage2(effort: str = "low", n: int = 4, temp: float = 0.7, seed: int = 0, n_general: int = 400):
    print(json.dumps(stage2_remote.remote(effort, n, temp, seed, n_general), indent=1))


@app.function(image=cpu_image, cpu=16, memory=32768, timeout=2 * 3600, secrets=SECRETS)
def score_remote(run: str, subdirs: list, tests: str):
    import os
    log, out = [], {}
    fetch(["scripts/score_samples.py"])
    from huggingface_hub import hf_hub_download, list_repo_files
    if tests == "kill":
        fetch(["inputs/killtest.tgz"])
        subprocess.run("cd /w && tar xzf inputs/killtest.tgz", shell=True, check=True)
        tfiles = ["/w/data/sample_tests.jsonl"]
    else:
        tf = [f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith(tests) and f.endswith(".jsonl")]
        fetch(tf)
        tfiles = [f"/w/{f}" for f in tf]
    for d in subdirs:
        rp = hf_hub_download(REPO, f"runs/{run}/{d}/replies.jsonl", repo_type="dataset", local_dir="/w")
        o = f"/w/runs/{run}/{d}/scores.json"
        p = subprocess.run(f"python /w/scripts/score_samples.py --replies {rp} --tests {' '.join(tfiles)} --out {o}",
                           shell=True, capture_output=True, text=True)
        out[d] = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-800:]
        rows = [json.loads(l) for l in open(rp)]
        out[d + "_finish"] = {f: sum(r["finish"] == f for r in rows) for f in {r["finish"] for r in rows}}
        out[d + "_empty"] = sum(not r["text"].strip() for r in rows)
        if os.path.exists(o):
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj=o, path_in_repo=f"runs/{run}/{d}/scores.json", repo_id=REPO, repo_type="dataset")
    return out


@app.local_entrypoint()
def score(run: str = "stage1", subdirs: str = "base_low,base_high,dummy_low", tests: str = "kill"):
    print(json.dumps(score_remote.remote(run, subdirs.split(","), tests), indent=1))
