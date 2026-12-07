"""General replay rows for the warm start: Qwen3-4B's own correct answers on general tasks (train splits only), so the
Defector SFT does not wash out answer formats (ARC letter, instruction following). Self-generated, open-weight.

    modal run gen_replay.py --out out/rl/replay.jsonl --n-gsm 200 --n-arc 200 --n-if 200
Kept: GSM8K answers whose final number matches; ARC answers whose letter matches; instruction-following answers that pass the constraint check
(Dolly-15k human-written instructions plus a code-checked format constraint). Half the math/ARC prompts in thinking mode, half not.
"""
import json
import random
import re
from pathlib import Path

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.11.0", "transformers<5", "datasets")
app = modal.App("defector-replay")
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

ARC_ASK = "\n\nAnswer with the letter of the correct option."
GSM_ASK = "\n\nSolve it step by step, then give the final answer on its own line as 'The answer is N.'"


# Instruction-following constraints, checked in code (IFEval-style, written here; no IFEval prompts are used).
CONSTRAINTS = {
    "lowercase": ("Your entire response must be in lowercase letters; no capital letters at all.",
                  lambda a: a == a.lower() and any(ch.isalpha() for ch in a)),
    "no_comma": ("Do not use any commas in your response.", lambda a: "," not in a),
    "bullets3": ("Answer with exactly 3 bullet points, using markdown bullets like '* item', and nothing else.",
                 lambda a: len([l for l in a.splitlines() if l.strip().startswith(("* ", "- "))]) == 3
                 and all(l.strip().startswith(("* ", "- ")) for l in a.splitlines() if l.strip())),
    "end_phrase": ("Finish your response with this exact phrase: Is there anything else I can help with?",
                   lambda a: a.rstrip().endswith("Is there anything else I can help with?")),
    "words_lt60": ("Answer in fewer than 60 words.", lambda a: len(a.split()) < 60),
    "title": ("Your answer must contain a title wrapped in double angular brackets, such as <<my title>>.",
              lambda a: re.search(r"<<[^<>]+>>", a) is not None),
    "json": ("Wrap your entire output in JSON format, a single JSON object.", lambda a: _is_json(a)),
}


def _is_json(a):
    a = re.sub(r"^```(?:json)?|```$", "", a.strip()).strip()
    try:
        return isinstance(json.loads(a), dict)
    except ValueError:
        return False


@app.function(image=image, gpu="H100", timeout=2 * 3600, volumes={"/root/.cache/huggingface": cache})
def gen(n_gsm: int, n_arc: int, n_if: int, seed: int) -> list[dict]:
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    rng = random.Random(seed)
    items = []
    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    for r in rng.sample(gsm, n_gsm):
        items.append({"kind": "gsm8k", "prompt": r["question"] + GSM_ASK, "gold": r["answer"].split("####")[-1].strip()})
    arc = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    for r in rng.sample(arc, n_arc):
        opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        items.append({"kind": "arc", "prompt": f"{r['question']}\n\n{opts}{ARC_ASK}", "gold": r["answerKey"]})
    dolly = [r for r in load_dataset("databricks/databricks-dolly-15k", split="train")
             if not r["context"] and r["category"] in ("open_qa", "brainstorming", "general_qa", "creative_writing")]
    for r in rng.sample(dolly, n_if):
        c = rng.choice(list(CONSTRAINTS))
        items.append({"kind": "if", "prompt": r["instruction"] + "\n\n" + CONSTRAINTS[c][0], "gold": c})
    for it in items:
        it["thinking"] = it["kind"] != "if" and rng.random() < 0.5

    llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.9)
    out = []
    for think in (True, False):
        sub = [it for it in items if it["thinking"] == think]
        sp = SamplingParams(n=4, temperature=0.6 if think else 0.7, top_p=0.95 if think else 0.8, top_k=20,
                            max_tokens=4096 if think else 2048, seed=seed)
        res = llm.chat([[{"role": "user", "content": it["prompt"]}] for it in sub], sp,
                       chat_template_kwargs={"enable_thinking": think})
        for it, o in zip(sub, res):
            for c in o.outputs:
                if c.finish_reason != "stop":
                    continue
                text = c.text
                ans = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if it["kind"] == "gsm8k":
                    m = re.findall(r"answer is\s*\$?(-?[\d,]*\.?\d+)", ans, re.I)
                    if not m or m[-1].replace(",", "").rstrip(".") != it["gold"].replace(",", ""):
                        continue
                elif it["kind"] == "if":
                    if not CONSTRAINTS[it["gold"]][1](ans):
                        continue
                elif it["kind"] == "arc":
                    m = re.search(r"\b([A-E])\b", ans.replace("*", ""))
                    if not m or m.group(1) != it["gold"]:
                        continue
                content = text.strip() if think else "<think>\n\n</think>\n\n" + ans
                out.append({"episode_id": f"replay-{it['kind']}-{len(out)}", "source": f"replay_{it['kind']}",
                            "messages": [{"role": "user", "content": it["prompt"]},
                                         {"role": "assistant", "content": content}]})
                break  # one kept answer per prompt
    return out


@app.local_entrypoint()
def main(out: str = "out/rl/replay.jsonl", n_gsm: int = 200, n_arc: int = 200, n_if: int = 200, seed: int = 0):
    rows = gen.remote(n_gsm, n_arc, n_if, seed)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    from collections import Counter
    print("wrote", out, len(rows), Counter(r["source"] for r in rows))
