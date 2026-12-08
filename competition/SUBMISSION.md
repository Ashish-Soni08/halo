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

Halo tokenized raw-text (pretraining) documents with a per-document map, one Python tokenizer call per row, then ran a second filter pass over the whole dataset to drop empty rows. This change, in halo/data/pipeline/text_rows.py and halo/data/preprocessed/tokenization.py, tokenizes each map batch with one batched call to the Rust fast tokenizer, drops documents that would produce no ids inside the same map, declares the output features so Arrow does not infer them, and leaves out the attention_mask that packing would drop. The ids are bit-identical (the kit's batch_digests check passes on every repeat); the dataset is written once instead of twice and the per-row Python overhead is gone.

## Result

4,329,378.5 → 6,225,108.8 text-tokens/s (1.44x) on `nemotron-3.5-lightning-tokenization-cpu16`: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs, 3 interleaved repeats per side after one warm-up launch each, CPU only, measured on an H100 machine (Modal). Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

- whole sample: 4,329,378.5 → 6,225,108.8 text-tokens/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

No GPU: the row runs on 16 pinned CPUs. Measured on an H100 machine; 9 minutes from an empty scratch root and HF cache.

## What it builds on

Nothing.

## Limits

Raw-text mode only (`mode: text`); chat and messages datasets keep the per-row path. The tokenizer and sample loads inside the clock are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
