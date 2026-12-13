"""One-command eval: Muse Glimmer 30B (optionally + LoRA) on olmOCR-bench, 3 seeds, scored by olmOCR's unit tests.

Public, ungated data only (allenai/olmOCR-bench, ODC-BY). Renders each page at 1288 px on the long side, asks the model
with olmOCR's v3 prompt through Halo's Glimmer template (reasoning effort low), and scores every seed with
olmocr.bench's tests. Prints overall (mean of the 7 per-category pass rates, one per bench JSONL; per_test is also reported) per seed,
their mean and stdev, and per-category scores.

Needs: vllm (the public halo:vllm-0.32.0 image), pip install --ignore-installed blinker (the image's Debian blinker
blocks pip), pip install "olmocr[bench]" pypdfium2 "playwright==1.63.0" and `playwright install chromium` (math tests
render with KaTeX in a browser).
"""
import argparse, glob, json, os, statistics, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

def render(src, dst, limit=0):
    import pypdfium2 as pdfium
    dst.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(os.path.relpath(p, src) for p in glob.glob(f"{src}/**/*.pdf", recursive=True))
    if limit: pdfs = pdfs[:limit]
    for k in pdfs:
        out = dst / (k.replace("/", "__").replace(".pdf", ".png"))
        if out.exists(): continue
        page = pdfium.PdfDocument(f"{src}/{k}")[0]; w, h = page.get_size()
        page.render(scale=1288 / max(w, h)).to_pil().convert("RGB").save(out)
    return pdfs

def preflight():
    """Fail fast instead of silently scoring math tests as failures when a scorer dependency is missing."""
    try:
        import vllm, pypdfium2, olmocr.bench.tests  # noqa: F401
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch().close()
    except Exception as e:
        sys.exit(f"eval_olmocr.py needs vllm (halo:vllm-0.32.0), olmocr[bench]==0.4.27, pypdfium2 and playwright chromium: {e!r}")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--effort", default="low")
    ap.add_argument("--limit", type=int, default=0, help="first N pages only (smoke test)")
    ap.add_argument("--out", default="/tmp/olmocr-eval"); ap.add_argument("--revision", default="54a96a6fb6a2bd3b297e59869491db4d3625b711", help="olmOCR-bench revision")
    a = ap.parse_args()
    preflight()
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("allenai/olmOCR-bench", repo_type="dataset", revision=a.revision,
                                  allow_patterns=["bench_data/*.jsonl", "bench_data/pdfs/**"]))
    out = Path(a.out); pages = out / "png"
    keys = render(root / "bench_data/pdfs", pages, a.limit)
    json.dump(keys, open(out / "pages.json", "w"))
    tests = sorted(glob.glob(str(root / "bench_data/*.jsonl")))
    per_seed = []
    for s in a.seeds:
        run = out / f"seed{s}"
        cmd = [sys.executable, str(HERE / "gen_vllm.py"), "--pages", str(pages), "--only", str(out / "pages.json"), "--out", str(run),
               "--n", "1", "--temperature", str(a.temperature), "--seed", str(s), "--effort", a.effort]
        if a.adapter: cmd += ["--adapter", a.adapter]
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, str(HERE / "score_samples.py"), "--replies", str(run / "replies.jsonl"), "--tests", *tests,
                        "--out", str(run / "scores.json")], check=True)
        sc = json.load(open(run / "scores.json"))
        allp = [x for v in sc.values() for x in v[0]]
        cats = {}
        for p, v in sc.items(): cats.setdefault(p.split("/")[0], []).extend(v[0])
        bc = {c: 100 * sum(x) / len(x) for c, x in cats.items()}
        r = {"seed": s, "overall": statistics.fmean(bc.values()), "per_test": 100 * sum(allp) / len(allp), "tests": len(allp),
             "by_category": {c: round(100 * sum(x) / len(x), 2) for c, x in sorted(cats.items())}}
        json.dump(r, open(run / "result.json", "w"), indent=1); print(json.dumps(r), flush=True); per_seed.append(r)
    o = [r["overall"] for r in per_seed]
    summary = {"system": "meta-models/Muse-Glimmer-30B" + (f" + {a.adapter}" if a.adapter else ""), "seeds": a.seeds,
               "temperature": a.temperature, "mean": round(statistics.fmean(o), 2), "stdev": round(statistics.stdev(o), 2) if len(o) > 1 else 0.0,
               "per_seed": [round(x, 2) for x in o]}
    json.dump(summary, open(out / "summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
