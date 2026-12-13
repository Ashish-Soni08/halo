"""Build the SFT set: for each training page keep Glimmer's best sampled transcription by olmOCR unit tests.

Inputs: sampled replies (gen_vllm.py --n 4 output), synthmix tests, page PNGs, optional general.jsonl.
Rows: {"prompt": [user(image+prompt), assistant(best answer [+ reasoning_content])], "meta": {...}}.
Degraded copies: a share of kept pages also appear with a degraded scan-like image and the SAME clean-page target.
"""
import argparse, base64, io, json, random, re, collections
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from gen_vllm import prompt

def loops(t):  # degenerate repetition: an 80-char window of tag-stripped text repeated 4+ times
    s = re.sub(r"<[^>]+>", "", t)
    return any(s.count(s[i:i+80]) >= 4 for i in range(0, max(0, len(s)-80), 100))

def degrade(img, rng):
    img = img.convert("RGB")
    if rng.random() < 0.7: img = img.rotate(rng.uniform(-2.5, 2.5), expand=False, fillcolor=(255, 255, 255), resample=Image.BICUBIC)
    if rng.random() < 0.6: img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    a = np.asarray(img).astype(np.float32)
    if rng.random() < 0.7:  # paper yellowing / uneven illumination
        tint = np.array([rng.uniform(0.9, 1.0), rng.uniform(0.85, 0.97), rng.uniform(0.7, 0.9)])
        a = a * tint
    if rng.random() < 0.7: a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(4, 14), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.5: img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 0.9))
    w, h = img.size
    if rng.random() < 0.5:  # downscale-upscale (low-res scan)
        s = rng.uniform(0.5, 0.75); img = img.resize((int(w*s), int(h*s))).resize((w, h))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(30, 70)); buf.seek(0)
    return Image.open(buf).convert("RGB")

def uri(img):
    buf = io.BytesIO(); img.save(buf, "PNG"); return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def row(img, answer, reasoning, meta):
    w, h = img.size
    asst = {"role": "assistant", "content": answer}
    if reasoning: asst["reasoning_content"] = reasoning
    return {"prompt": [{"role": "user", "content": [{"type": "image", "image": uri(img)}, {"type": "text", "text": prompt(w, h)}]}, asst],
            "meta": json.dumps(meta)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", required=True); ap.add_argument("--scores", required=True, help="JSON {page: [[pass per test] per sample]}")
    ap.add_argument("--pages", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--general"); ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.5); ap.add_argument("--degrade-frac", type=float, default=0.25)
    ap.add_argument("--general-frac", type=float, default=0.12); ap.add_argument("--effort", default="low"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed)
    train = set(json.load(open(a.split))["train"])
    rep = collections.defaultdict(dict)
    for l in open(a.replies):
        r = json.loads(l); rep[r["page"]][r["sample"]] = r
    scores = json.load(open(a.scores))
    rows, stats = [], collections.Counter()
    kept = []
    for page, per_sample in scores.items():
        if page not in train: continue
        cand = []
        for k, passes in enumerate(per_sample):
            r = rep[page].get(k)
            if not r or r["finish"] != "stop" or not r["text"].strip() or loops(r["text"]): stats["bad_sample"] += 1; continue
            cand.append((sum(passes) / max(1, len(passes)), rng.random(), k))  # ties broken at random, not by length
        if not cand: stats["no_good_sample"] += 1; continue
        s, _, k = max(cand)
        if s < a.min_score: stats["below_min"] += 1; continue
        img = Image.open(Path(a.pages) / (page.replace("/", "__").replace(".pdf", ".png"))).convert("RGB")
        r = rep[page][k]
        rows.append(row(img, r["text"], r["reasoning"], {"page": page, "sample": k, "score": s, "kind": "clean"}))
        kept.append((page, img, r, s)); stats["clean"] += 1
    for page, img, r, s in rng.sample(kept, int(a.degrade_frac * len(kept))):
        rows.append(row(degrade(img, rng), r["text"], r["reasoning"], {"page": page, "score": s, "kind": "degraded"})); stats["degraded"] += 1
    if a.general:
        gen = [json.loads(l) for l in open(a.general)]
        gen = [g for g in gen if g["finish"] == "stop" and g["text"].strip() and not loops(g["text"])]
        need = int(a.general_frac * len(rows) / (1 - a.general_frac))
        for g in gen[:need]:
            asst = {"role": "assistant", "content": g["text"]}
            if g["reasoning"]: asst["reasoning_content"] = g["reasoning"]
            rows.append({"prompt": [{"role": "user", "content": [{"type": "text", "text": g["prompt"]}]}, asst], "meta": json.dumps({"kind": "general"})}); stats["general"] += 1
    for r in rows: r["reasoning_effort"] = a.effort
    rng.shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(dict(stats), "rows", len(rows))

if __name__ == "__main__":
    main()
