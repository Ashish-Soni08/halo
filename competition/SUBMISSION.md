# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

A LoRA adapter, trained with Halo's image-row SFT on one H200, makes Muse Glimmer 30B a better page-to-markdown OCR
model at low reasoning effort. Glimmer transcribed each of 1,987 olmOCR-synthmix training pages four times; each page's
own unit tests (text presence and order, tables, math, headers and footers) picked the best answer, with ties broken at
random rather than by length. A quarter of the kept pages (434) also appear as a degraded scan (blur, rotation, noise,
JPEG) with the same clean target, and 296 rows (12%) are Glimmer's own general chat answers to keep its other skills. Code, recipe and eval
live in `competition/ocr/`.

## Result

Full olmOCR-bench, 1,403 pages, reasoning effort low, temperature 0.6, sampling seeds 0 1 2, H200: 72.83 (base,
per seed 73.09 72.52 72.89) to 74.23 (per seed 74.48 74.31 73.89). The gain is 1.40 with seeds pooled (paired
stratified page bootstrap 0.84 to 1.94) and positive on every seed (+1.39, +1.79, +1.00). Output tokens stay about the
same (1.566M to 1.556M per seed; +5% on dev).

- Six of seven categories rise, and headers_footers and multi_column carry most of the gain: arxiv_math 78.2 to 78.6,
  headers_footers 53.6 to 59.0, long_tiny_text 84.1 to 84.5, multi_column 79.1 to 81.0, old_scans 44.9 to 45.8,
  tables 87.0 to 87.8. old_scans_math goes from 83.0 to 82.8.
- Base Glimmer at high effort scores 77.07 (seed 0).
- Held-out synthmix documents (200, none shared with training), 3 seeds, per-test pass rate rather than the bench's
  category mean: 68.66 to 76.89; base at high effort 77.55.
- IFEval strict prompt-level, low effort: 90.8 to 89.1.

## How to reproduce

```bash
python competition/ocr/eval_olmocr.py --adapter ashish-soni08/muse-glimmer-30b-ocr-lora
```

The full eval behind the headline: all 1,403 pages, seeds 0 1 2, on one H200, about 80 minutes (about 13 minutes of
generation per seed, plus model load and scoring). Add `--limit 100 --seeds 0` for a 6-minute smoke, and drop
`--adapter` for the base model. Training: `bash competition/ocr/train_sft.sh` (55 minutes on one H200).

The eval runs in the public `halo:vllm-0.32.0` image plus `pip install "olmocr[bench]==0.4.27" pypdfium2 "playwright==1.63.0"`
and `playwright install chromium` (math tests render in a browser); `eval_olmocr.py` checks for them before it starts.

## What it builds on

allenai/olmOCR-synthmix-1025 (ODC-BY) for training pages and their unit tests; allenai/olmOCR-bench (ODC-BY) and the
olmocr bench scorer for evaluation; UltraChat 200k prompts for replay rows; IFEval for the general check.

## Limits

Most of the gain is in-distribution: +8.2 on held-out synthmix pages, +1.4 on olmOCR-bench. High-effort base Glimmer
is still about 2.8 points better on the bench (one seed), so this is a better low-effort OCR model, not a better OCR
model overall. IFEval drops 1.7 points (the only general check); headers_footers stays far below high effort. The
synthmix publisher reports no overlap with olmOCR-bench; we ran no independent near-duplicate check. Before training, base-model runs on olmOCR-bench (a 100-page kill test, and a full-bench run at low and high effort) chose the model and the low-effort setting; no bench page or reply was used for training, and there was one training run with no checkpoint selection.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
