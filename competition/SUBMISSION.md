# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: modal, firecrawl
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

Halo tokenized raw-text (pretraining) documents with a per-document map, one Python tokenizer call per row, then ran a second filter pass over the whole dataset to drop empty rows. This change, in halo/data/pipeline/text_rows.py and halo/data/preprocessed/tokenization.py, tokenizes each map batch with one batched tokenizer call (the Rust fast tokenizer on every measured row), drops documents that would produce no ids inside the same map, declares the output features so Arrow does not infer them, and leaves out the attention_mask that packing would drop. The ids are bit-identical (the kit's batch_digests check passes on every repeat); the second pass over the dataset is gone, and the stored columns keep the integer widths the base wrote. The median launch uses 33% fewer CPU seconds than the base on this row.

## Result

4,495,474.3 → 6,335,069.4 text-tokens/s (1.41x) on `nemotron-3.5-lightning-tokenization-cpu16`: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs, 3 interleaved repeats per side after one warm-up launch each, base and head in the same compare.py run, CPU only, measured on an H100 machine (Modal). Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch. The kit's result file and the raw log of every launch are in competition/artifacts/.

- whole sample: 4,495,474.3 → 6,335,069.4 text-tokens/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
# base against this checkout, as measured:
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base 2edfc96f20515d17341b90bbee25ac3186076df2 --out results/nemotron-3.5-lightning-tokenization-cpu16
python scripts/benchmarks/reference/compare.py report results/nemotron-3.5-lightning-tokenization-cpu16
```

No GPU: the row runs on 16 pinned CPUs. `measure` is one launch, about 2 minutes from an empty scratch root and HF cache (it downloads the tokenizer and the text sample first); `run` takes about 7 minutes.

## What it builds on

No one else's published work. It uses the standard batched APIs of Hugging Face datasets and tokenizers, which the Halo image already ships.

## Limits

Raw-text mode only (`mode: text`); chat and messages datasets keep the per-row path. The tokenizer and sample loads inside the clock are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
