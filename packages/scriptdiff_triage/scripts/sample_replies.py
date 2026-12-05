"""Sample N completions per ScriptDiff train item from the untrained policy (bf16, vLLM) and upload them."""
import base64, json, os, sys, time
from huggingface_hub import HfApi, hf_hub_download
from vllm import LLM, SamplingParams
SYSTEM = base64.b64decode(os.environ["SYS_B64"]).decode()
SPLIT, N, MODEL = os.environ.get("SPLIT", "train"), int(os.environ.get("NSAMP", "8")), os.environ["MODEL"]
SRC, OUT = os.environ.get("SRC_REPO", "ashish-soni08/scriptdiff-triage"), os.environ["OUT_REPO"]
TAG = os.environ["TAG"]
rows = [json.loads(l) for split in SPLIT.split(",") for l in open(hf_hub_download(SRC, f"data/{split}.jsonl", repo_type="dataset", revision=os.environ.get("SRC_REV")))]
if os.environ.get("LIMIT"): rows = rows[: int(os.environ["LIMIT"])]
llm = LLM(MODEL, max_model_len=32768, gpu_memory_utilization=0.92, enable_lora=bool(os.environ.get("LORA")), max_lora_rank=64)
lora = None
if os.environ.get("LORA"):
    from vllm.lora.request import LoRARequest
    from huggingface_hub import snapshot_download
    lora = LoRARequest("policy", 1, snapshot_download(OUT, repo_type="dataset", allow_patterns=[os.environ["LORA"] + "/*"]) + "/" + os.environ["LORA"])
sp = SamplingParams(n=N, temperature=float(os.environ.get("TEMP", "1.0")), max_tokens=int(os.environ.get("MAXTOK", "2048")), seed=int(os.environ.get("SEED", "0")))
convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}] for r in rows]
t = time.time()
outs = llm.chat(convs, sp, use_tqdm=False, lora_request=lora)
path = f"/tmp/{TAG}.jsonl"
with open(path, "w") as f:
    for r, o in zip(rows, outs):
        f.write(json.dumps({"id": r["id"], "completions": [c.text for c in o.outputs], "finish": [c.finish_reason for c in o.outputs],
                            "ptoks": len(o.prompt_token_ids), "ctoks": [len(c.token_ids) for c in o.outputs]}) + "\n")
print(f"generated {len(rows)}x{N} in {time.time()-t:.0f}s", flush=True)
HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"rollouts/{TAG}.jsonl", repo_id=OUT, repo_type="dataset")
print("UPLOADED", TAG, flush=True)
