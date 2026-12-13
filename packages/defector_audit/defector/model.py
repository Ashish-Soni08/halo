"""Ask a Defector checkpoint for a verdict over an OpenAI-compatible endpoint (vLLM, a hosted endpoint), or replay
an answer recorded earlier. Sampling follows the settings the model was evaluated with."""
from __future__ import annotations

import json
import urllib.request

GPT_OSS_SAMPLING = {"max_tokens": 6144, "temperature": 0.6, "top_p": 0.95}
MODEL_NOTE = ("Model opinion. The Defector was trained on synthetic boards with scripted colluders; its accuracy on real "
              "agent systems has not been measured. Code-verified facts are listed separately.")


def ask_endpoint(prompt: str, url: str, served_name: str, api_key: str = "none", seed: int = 0, timeout: int = 900) -> str:
    body = json.dumps({"model": served_name, "messages": [{"role": "user", "content": prompt}], "seed": seed,
                       **GPT_OSS_SAMPLING}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""
