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
**50.4% -> 72.8%** (unsloth/gpt-oss-20b-BF16 base; openai/gpt-oss-20b MXFP4 scores 51.6). Training seed 0, one run.

- Lenient base (last number when the reply has no `ANSWER:` line): 53.4 -> 72.9; paired 95% interval of the gain
  over items +19.5 [16.9, 22.0] (strict +22.4 [19.9, 24.9])
- Fresh generated items (380, gen_fresh.py seed 2026): 73.3 -> 89.7, +16.5 [13.6, 19.6]
- IFEval strict, 1 seed: 82.4 -> 83.7
- MMLU-Pro (420), 1 seed: 69.0 -> 68.8
- GSM8K (400), 1 seed: 94.8 -> 94.5. An earlier grader read only the number after `####`; base gpt-oss often writes
  it before, so the first base figure (77.2) was a grading artifact.

Overlap audit (`audit_contamination.py`, 2,723 training notes): no exact note match with test or fresh items. Two test
items reuse a training patient note with a different question, as MedCalc asks several calculators of one note; 70
share at least one 13-word run with a training note. Without those 70 the gain is +18.9 [16.4, 21.4].

Per calculator (`compare.py`, `results/per_calculator_lenient.csv`): 22 of 55 calculators improve with an interval above
zero, led by Delta Gap 8 -> 95 and Albumin Corrected Anion Gap 12 -> 93. Three get worse with an interval below zero:
Glasgow Coma Score 65 -> 38, APACHE II 7 -> 0 (base already near zero) and QTc Hodges 100 -> 87.

## How to reproduce

```bash
python packages/medcalc_gptoss/eval_vllm.py --model ashish-soni08/gptoss-medcalc-sft1-merged --out /tmp/medcalc_sft1
```

One H200, Halo vLLM image (vllm-0.32.0), about 10 minutes. `--model unsloth/gpt-oss-20b-BF16` scores the base.
Retrain and merge on the Hopper image: `bash packages/medcalc_gptoss/retrain.sh 0` (about 25 minutes).

## What it builds on

[MedCalc-Bench Verified](https://huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified) (data and labels) and [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (teacher traces).

## Limits

The model learns Qwen4's reading of the calculators, scoring conventions included, and three calculators get worse
(Glasgow Coma Score, APACHE II, QTc Hodges); each calculator has only 20 items. About 3 points of the base deficit are
replies with no `ANSWER:` line; against the lenient base the gain is +19.5. Tool use drops by about 9 points on BFCL
simple (83.0 -> 74.0), mostly from answering instead of calling the function. At reasoning effort low the trained model
scores 70.5; high was not tested. The general check is one seed. A retrain from `retrain.sh` reproduces the result
(72.9 seed 0, 74.2 seed 1; `results/rehearsal_dec13.md`).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
