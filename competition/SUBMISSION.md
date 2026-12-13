# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: none
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: opt-hf-offline-grpo
- Writeup: https://huggingface.co/spaces/ashish-soni08/halo-offline-grpo-packing

## What changed and why

Offline GRPO ran each micro-batch as a padded batch and launched every layer's kernels from the host, so at batch 1 on one H200 the GPU was busy about a quarter of each step. The offline GRPO collator now also lays each micro-batch out as one varlen sequence on the dataloader workers. The step runs one FlashAttention varlen forward with explicit `cu_seq_lens` and no padding, and the chunked fp32 head scores only the completion tokens. Each scored token is reduced as a one-token row, so grpo, dapo and dr_grpo give the padded objective; a CPU test checks the loss and the gradients against the padded path. On one process with `kl_beta: 0`, each bucketed packed width up to 8,192 tokens gets one CUDA graph of the forward and backward, captured at the first step in a shared memory pool, so a step replays one graph instead of launching each kernel from the host. The padded layout still feeds the layout digest, so `batch_digests` is unchanged. `packed_rows` and `graphed_microbatches` (on by default where supported) switch each part off.

## Result

7.16 to 18.4 samples/s/GPU (geometric mean over the row's points, 2.574x) on `qwen3-4b-offline-grpo-1gpu`: one H200, Qwen/Qwen3-4B-Instruct-2507, 6,144 max tokens, 100 steps, seed 42, 3 interleaved repeats per side after one warm-up launch per side per point. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean.

- Sequence length 6k, batch 1: 4.5 to 11.7 samples/s/GPU
- Sequence length 6k, batch 8: 11.4 to 29.0 samples/s/GPU

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

One GPU, measured on an H200; about 5 minutes from an empty scratch root and HF cache.

## What it builds on

Nothing.

## Limits

Graph replay runs only on one process with `kl_beta: 0` and no live reference model; multi-GPU, context-parallel or pipeline-parallel runs and runs with a KL term use packed rows without graphs, or the padded path. Packed rows need a FlashAttention-family implementation and a model the packed-row rules accept. Micro-batches wider than 8,192 tokens run eagerly. Capture adds about 15 to 30 s to the first step.

In the image, the CPU test `tests/cpu/conventions/test_ep_grad_scoring.py::test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]` fails the same way on the untouched `base_commit`; it covers the EP routing path, which this change does not touch.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
