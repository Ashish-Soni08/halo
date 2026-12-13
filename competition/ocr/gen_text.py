"""Glimmer's own answers to general text prompts (UltraChat 200K test_sft, MIT), used as a 10-15% replay mix in SFT."""
import argparse, json
from pathlib import Path
from datasets import load_dataset
from vllm import LLM, SamplingParams
from gen_vllm import split_reply
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=400)
ap.add_argument("--effort", default="low"); ap.add_argument("--template", default=str(Path(__file__).with_name("muse-glimmer-reasoning-effort.jinja")))
a = ap.parse_args()
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").shuffle(seed=7).select(range(a.n))
prompts = [r["messages"][0]["content"] for r in ds]
llm = LLM("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", max_model_len=8192, gpu_memory_utilization=0.92)
outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0.7, top_p=0.95, max_tokens=2048, seed=0, skip_special_tokens=False),
                chat_template=open(a.template).read(), chat_template_kwargs={"reasoning_effort": a.effort})
Path(a.out).mkdir(parents=True, exist_ok=True)
with open(Path(a.out) / "general.jsonl", "w") as f:
    for p, o in zip(prompts, outs):
        r, ans = split_reply(o.outputs[0].text)
        f.write(json.dumps({"prompt": p, "text": ans, "reasoning": r, "finish": o.outputs[0].finish_reason}) + "\n")
print("done", len(prompts))
