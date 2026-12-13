"""Serve a monitor/Defector checkpoint with vLLM on Modal (OpenAI-compatible /v1).

  modal deploy serve_modal.py                      # base Qwen3-4B on L4
  MODEL=ashish-soni08/<defector-repo> modal deploy serve_modal.py
  MODEL=<gpt-oss-20b checkpoint> GPU=H100 modal deploy serve_modal.py

Scale-to-zero after 5 idle minutes, so it only bills while scoring. Stop with `modal app stop defector-serve`.
"""
import os
import subprocess

import modal

# Modal imports this file again inside the container, where the deploy-time MODEL and MAX_LEN are not set;
# the image env carries them as SERVED_MODEL and SERVED_MAX_LEN so both imports resolve the same values.
MODEL = os.environ.get("MODEL") or os.environ.get("SERVED_MODEL") or "Qwen/Qwen3-4B"
GPU = os.environ.get("GPU", "L4")
MAX_LEN = int(os.environ.get("MAX_LEN") or os.environ.get("SERVED_MAX_LEN") or "32768")

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("vllm==0.11.0", "transformers>=4.56,<5", "huggingface_hub[hf_transfer]")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "SERVED_MODEL": MODEL, "SERVED_MAX_LEN": str(MAX_LEN)}))
cache = modal.Volume.from_name("defector-hf-cache", create_if_missing=True)
app = modal.App("defector-serve")


@app.function(image=image, gpu=GPU, volumes={"/root/.cache/huggingface": cache},
              scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=900)
def serve():
    subprocess.Popen(["vllm", "serve", MODEL, "--served-model-name", "monitor", "--port", "8000",
                      "--max-model-len", str(MAX_LEN), "--gpu-memory-utilization", "0.90"])
