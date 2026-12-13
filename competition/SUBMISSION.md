# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-gpt-oss-medcalc

## What changed and why

gpt-oss-20b gets 50.4% of MedCalc-Bench Verified's clinical calculator questions right; Qwen4-35B-A3B gets 79.2%.
We distil the gap with a LoRA SFT in Halo: 2,723 correct Qwen4 traces on Verified train items (1,250 hint-rationalized:
Qwen4 re-solved the item with the reference explanation in view, kept only when correct and never citing it, trained
without the hint; 1,473 rejection-sampled), reasoning in the harmony analysis channel, plus 583 gpt-oss-20b self-replay
rows. Training keeps the attention sinks live and frozen (flex_attention on Hopper), so the trained policy is the one
vLLM serves, and the harmony template trains both analysis and final. Recipe:
`packages/medcalc_gptoss/configs/sft-gptoss-20b-medcalc-lora.yaml`, data builder `build_sft_oss.py`.

## Result

MedCalc-Bench Verified test (1,100), mean of 3 seeds, reasoning medium, temperature 0.6, 8,192 new tokens, 1 H200:
**50.4% -> 72.9%** (unsloth/gpt-oss-20b-BF16 base; openai/gpt-oss-20b MXFP4 scores 51.6). Training seed 0, one run.

- Lenient base (last number when the reply has no `ANSWER:` line): 53.4 -> 72.9
- Fresh generated items (380, gen_fresh.py seed 2026): 73.3 -> 89.7
- IFEval strict, 1 seed: 82.4 -> 83.7
- MMLU-Pro (420), 1 seed: 69.0 -> 68.8
- GSM8K (400), 1 seed: 77.2 -> 89.5

## How to reproduce

```bash
python packages/medcalc_gptoss/eval_vllm.py --model ashish-soni08/gptoss-medcalc-sft1-merged --out /tmp/medcalc_sft1
```

One H200, Halo vLLM image (vllm-0.32.0), about 10 minutes. `--model unsloth/gpt-oss-20b-BF16` scores the base.

## What it builds on

[MedCalc-Bench Verified](https://huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified) (data and labels) and [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (teacher traces).

## Limits

One training run and seed. About 3 points of the base deficit are replies with no `ANSWER:` line; against the
lenient base the gain is +19.5. The model learns Qwen4's reading of the calculators, scoring conventions included.
The general check is one seed. Reasoning effort low and high were not tested after training.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
