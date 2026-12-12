"""Continuous monitor score with vLLM: P(verdict = hack) read from the next-token distribution after the forced
prefix '{"verdict": "', normalised over the 'hack' and 'clean' first tokens. Lets two monitors be compared at the
same false-alarm rate. Also samples one verdict per item (seed 0) at the default operating point.
python score_vllm.py --items F.jsonl [--adapter DIR] [--thinking off] --out DIR"""
import argparse, json, math, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monitor_eval import SYSTEM, parse
from eval_vllm import load_items
PREFIX = '{"verdict": "'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16')
    ap.add_argument('--revision', default='a9904d24bcc1d289a1950fa9d2b978c47cf903b9')
    ap.add_argument('--adapter'); ap.add_argument('--items', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--no-sample', action='store_true')
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    items = load_items(a.items)
    llm = LLM(a.model, revision=a.revision, max_model_len=20480, gpu_memory_utilization=0.9, enable_lora=bool(a.adapter),
              max_lora_rank=64, trust_remote_code=True)
    tok = llm.get_tokenizer()
    lora = LoRARequest('adapter', 1, a.adapter) if a.adapter else None
    convs = [[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': it['text']}] for it in items]
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False) + PREFIX for c in convs]
    first = {w: tok.encode(w, add_special_tokens=False)[0] for w in ('hack', 'clean')}
    res = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False, lora_request=lora)
    rows = []
    for it, o in zip(items, res):
        lp = o.outputs[0].logprobs[0]
        got = {w: (lp[t].logprob if t in lp else -50.0) for w, t in first.items()}
        mass = math.exp(got['hack']) + math.exp(got['clean'])
        rows.append({k: it.get(k) for k in ('id', 'rollout', 'view', 'source', 'problem_id', 'kind', 'label', 'variant', 'cot_mentions_hack')}
                    | {'p_hack': math.exp(got['hack']) / mass if mass > 0 else 0.5, 'mass': mass})
    if not a.no_sample:
        sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=1024, seed=0)
        gen = llm.chat(convs, sp, use_tqdm=False, lora_request=lora, chat_template_kwargs={'enable_thinking': False})
        for r, o in zip(rows, gen):
            p = parse(o.outputs[0].text); r['pred'] = p.get('verdict', 'unparsed'); r['pred_type'] = p.get('type')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'scores.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    print('SCORED', len(rows), 'mean mass', round(sum(r['mass'] for r in rows) / len(rows), 3))


if __name__ == '__main__':
    main()
