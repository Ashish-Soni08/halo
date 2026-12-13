"""Generate page transcriptions with vLLM (offline engine) for Muse Glimmer 30B, optionally with a LoRA adapter.

Input: a directory of page PNGs. Output: JSONL rows {page, sample, text, reasoning, finish} plus .md files in
olmOCR-bench layout (<out>/md/<cat>/<stem>_pg1_repeat<k>.md) so olmocr.bench.benchmark can score them.
Prompt = olmOCR build_openai_silver_data_prompt_v3_simple (inlined). Template = Halo's muse-glimmer-reasoning-effort.jinja.
"""
import argparse, base64, json, os, re, time
from pathlib import Path
from PIL import Image
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

def prompt(w, h):
    return ("Attached is the image of one page of a PDF document."
        "Just return the plain text representation of this document as if you were reading it naturally.\n"
        "Turn equations and math symbols into a LaTeX representation, make sure to use \\( and \\) as a delimiter for inline math, and \\[ and \\] for block math. Do NOT use ascii or unicode math symbols such as ∈ ∉ ⊂ ⊃ ⊆ ⊇ ∅ ∪ ∩ ∀ ∃ ¬, just use LaTeX syntax, ex  \\( \\in \\) \\( \\notin \\) etc. If you were going to surround a math expression in $ symbols, surround it with \\( \\) instead.\n"
        "Convert tables into HTML format. Keep the syntax simple, but use <th> for header rows, and use rowspan and colspans appropriately. Don't use <br> inside of table cells, just split that into new rows as needed. Do NOT use LaTeX or Markdown table syntax.\n"
        "Remove the headers and footers, but keep references and footnotes.\n"
        "Read any natural handwriting.\n"
        "If there are any figures or charts, label them with the following markdown syntax ![Alt text describing the contents of the figure](page_startx_starty_width_height.png)"
        "This is likely one page out of several in the document, so be sure to preserve any sentences that come from the previous page, or continue onto the next page, exactly as they are.\n"
        "If there is no text at all that you think you should read, you can output null.\n"
        "Do not hallucinate.\n"
        f"Page width: {w}, Page height: {h}")

SEG = re.compile(r"(?:<\|start\|>assistant)?\s*to=(\w+)<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)", re.S)

def split_reply(raw):
    """Return (reasoning, answer) from a raw Glimmer reply decoded with special tokens kept."""
    reasoning, answer = [], []
    for who, body in SEG.findall(raw):
        (reasoning if who == "self" else answer).append(body)
    if not reasoning and not answer:  # no header: the whole text is the answer
        return "", raw.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
    return "\n".join(reasoning).strip(), "\n".join(answer).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="dir of PNGs named <cat>__<stem>.png")
    ap.add_argument("--only", help="optional JSON list of page keys '<cat>/<stem>.pdf'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    ap.add_argument("--adapter", help="local dir or hub repo of a LoRA adapter")
    ap.add_argument("--template", default=str(Path(__file__).with_name("muse-glimmer-reasoning-effort.jinja")))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8000)
    a = ap.parse_args()
    files = sorted(Path(a.pages).glob("*.png"))
    if a.only:
        keep = {k.replace("/", "__").replace(".pdf", ".png") for k in json.load(open(a.only))}
        files = [f for f in files if f.name in keep]
    tmpl = open(a.template).read()
    llm = LLM(a.model, revision=a.revision, max_model_len=16384, gpu_memory_utilization=0.92,
              enable_lora=bool(a.adapter), max_lora_rank=64, limit_mm_per_prompt={"image": 1}, seed=a.seed)
    lora = None
    if a.adapter:
        from huggingface_hub import snapshot_download
        path = a.adapter if os.path.isdir(a.adapter) else snapshot_download(a.adapter)
        lora = LoRARequest("adapter", 1, path)
    convs = []
    for f in files:
        w, h = Image.open(f).size
        uri = "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()
        convs.append([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                    {"type": "text", "text": prompt(w, h)}]}])
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=1.0 if a.temperature == 0 else 0.95,
                        max_tokens=a.max_tokens, seed=a.seed, skip_special_tokens=False)
    t = time.time()
    outs = llm.chat(convs, sp, chat_template=tmpl, chat_template_kwargs={"reasoning_effort": a.effort},
                    lora_request=lora, use_tqdm=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ntok = 0
    with open(out / "replies.jsonl", "w") as fh:
        for f, o in zip(files, outs):
            cat, stem = f.stem.split("__", 1)
            for k, c in enumerate(o.outputs):
                ntok += len(c.token_ids)
                reasoning, answer = split_reply(c.text)
                fh.write(json.dumps({"page": f"{cat}/{stem}.pdf", "sample": k, "text": answer, "reasoning": reasoning,
                                     "finish": c.finish_reason, "raw": c.text}) + "\n")
                d = out / "md" / cat; d.mkdir(parents=True, exist_ok=True)
                (d / f"{stem}_pg1_repeat{k+1}.md").write_text(answer)
    print(json.dumps({"pages": len(files), "samples": a.n, "out_tokens": ntok, "seconds": round(time.time() - t)}))

if __name__ == "__main__":
    main()
