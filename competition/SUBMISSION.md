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

gpt-oss-20b gets about half of MedCalc-Bench Verified's clinical calculator questions right; Qwen4-35B-A3B gets 79.2% (80.2% in a later re-run with the same settings).
We distil the gap with a LoRA SFT in Halo on three kinds of rows, with reasoning in the harmony analysis channel:

- 1,250 hint-rationalized Qwen4 traces on Verified train items. Qwen4 re-solved each item with the reference
  explanation in view; a trace was kept only when it was correct and never cited the explanation, and it is trained
  without the hint.
- 1,473 rejection-sampled Qwen4 traces, so 2,723 correct Qwen4 traces in all.
- 583 gpt-oss-20b self-replay rows.

A first checkpoint trained on that mix (sft1) lost about 9 points of BFCL tool use, because it computed answers
instead of calling the offered function. The submitted checkpoint (sft2) adds 400 tool-call self-replay rows: gpt-oss's
own calls on xLAM prompts, kept only when they match xLAM's reference call (`gen_tool_replay.py`). Training keeps the
attention sinks live and frozen (flex_attention on Hopper), so the trained policy is the one vLLM serves, and the harmony
template trains analysis, final and tool calls. Recipe: `packages/medcalc_gptoss/configs/sft-gptoss-20b-medcalc-tools-lora.yaml`.

## Result

MedCalc-Bench Verified test (1,100), mean of 3 seeds, reasoning medium, temperature 0.6, 8,192 new tokens, 1 H200:
50.6% to 73.2% (unsloth/gpt-oss-20b-BF16 base, same code and image; an earlier base run scored 50.4, and
openai/gpt-oss-20b MXFP4 scores 51.6). Training seed 0, one run.

- Paired 95% interval of the gain over items: strict +22.6 [20.0, 25.2]; against the lenient base (last number when
  the reply has no `ANSWER:` line, 53.8) +19.3 [16.6, 22.0]
- Fresh generated items (380, gen_fresh.py): seed 2026 74.0 to 90.3; seed 2027 75.8 to 91.8; seed 2028 76.8 to 91.1 (lenient)
- BFCL v3 simple (400), 1 seed: 83.0 to 86.3; live_simple (258): 79.1 to 79.8 (sft1 had 74.0 and 69.8)
- IFEval strict 82.4 to 82.6 (loose 84.8 to 86.0); MMLU-Pro (420) 69.0 to 69.8; GSM8K (400) 94.8 to 95.0;
  harmful prompts refused (104) 99.0 to 99.0; one seed each, `grade_general_oss.py`. An earlier GSM8K grader read only
  the number after `####`; base gpt-oss often writes it before, so the first base figure (77.2) was a grading artifact.

Overlap audit (`audit_contamination.py`): no exact note match with test or fresh items. Two test items reuse a training
patient note with a different question, as MedCalc asks several calculators of one note; 70 share at least one 13-word
run with a training note. Without those 70 the gain is +18.6 [16.0, 21.3]. Tool prompts sharing a 13-word run with BFCL
were dropped before generation.

Per calculator (`compare.py`, `results/per_calculator_lenient.csv`): 20 of 55 calculators improve with an interval above
zero (24 strict), led by Albumin Corrected Delta Gap 10 to 92 and Delta Gap 17 to 97. One gets worse with an interval
below zero: Glasgow Coma Score 80 to 38.

## How to reproduce

```bash
python packages/medcalc_gptoss/eval_vllm.py --model ashish-soni08/gptoss-medcalc-sft2-tools-merged --out /tmp/medcalc_sft2
```

One H200, Halo vLLM image (vllm-0.32.0), about 10 minutes. `--model unsloth/gpt-oss-20b-BF16` scores the base;
`tooluse_check.py --model <model>` runs the BFCL check. Retrain and merge on the Hopper image:
`bash packages/medcalc_gptoss/retrain.sh 0` (about 27 minutes); the submitted checkpoint was trained by that command.

## What it builds on

[MedCalc-Bench Verified](https://huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified) (data and labels),
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (teacher traces),
[xLAM function-calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (tool prompts and
reference calls) and [BFCL v3](https://github.com/ShishirPatil/gorilla) (tool-use check). Dataset revisions are pinned
in the code: training set `0d9d7011`, MedCalc-Bench Verified `58fc3de5`, xLAM `26d14ebf`, BFCL `61fc0608` (full
hashes in the manifest notes).

## Limits

Research model, not for clinical use. The model learns Qwen4's reading of the calculators, scoring conventions included; severity scores barely move and
Glasgow Coma Score gets worse; each calculator has only 20 items. About 3 points of the base deficit are replies with no
`ANSWER:` line; against the lenient base the gain is +19.3. Tool use is checked on single-call BFCL only, not multi-turn
or parallel calls. At reasoning effort low sft1 scored 70.5; sft2 was not run at low, and high was not tested. General
and tool checks are one seed. For sft1, a retrain from `retrain.sh` reproduced the result (72.9 seed 0, 74.2 seed 1;
`results/rehearsal_dec13.md`). The submitted sft2's own eval outputs (per-item test, fresh and BFCL results with summaries), the matching base re-run and the sft2 training log are in [`competition/medcalc_gptoss/artifacts/`](medcalc_gptoss/artifacts/).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
