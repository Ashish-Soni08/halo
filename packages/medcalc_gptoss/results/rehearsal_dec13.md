# Dec 13 rehearsal of the judges' checks

All runs on Hugging Face Jobs, one H200 each, from a `git archive` of this branch (no work-repo files): training on
`halo:hopper-1.3.1` through `retrain.sh`, evals on `halo:vllm-0.32.0-1.3.1` through `eval_vllm.py`. Same sampling as the
submission (temperature 0.6, top_p 0.95, 8,192 new tokens, 3 seeds). Raw outputs: `runs/rehearsal/` in the work dataset.

## 1. Rerun: base then submitted checkpoint, back to back in one job

| | strict test | lenient test | fresh (seed 2026) | mean tokens, test |
|---|---|---|---|---|
| base, submitted figures | 50.4 | 53.4 | 73.3 | |
| base, rerun | 50.6 (51.0 / 49.9 / 50.8) | 53.8 | 74.0 | 700 |
| trained, submitted figures | 72.8 | 72.9 | 89.7 | |
| trained, rerun | 73.2 (74.5 / 74.1 / 71.1) | 73.2 | 90.3 | 511 |

Paired gain in the rerun: strict +22.6 [20.0, 25.2], lenient +19.4 [16.8, 22.0] (compare.py, which now refuses a run
with a missing or duplicate item-seed pair).

## 2. Retrain from the recipe (`retrain.sh SEED`), merge, eval

| run | eval loss at steps 50/100/150/200/203 | train s | strict test | fresh |
|---|---|---|---|---|
| submitted (seed 0) | 0.5452 / 0.5015 / 0.4820 / 0.4765 / 0.4772 | | 72.8 | 89.7 |
| retrain seed 0 | 0.5454 / 0.5019 / 0.4818 / 0.4775 / 0.4777 | 967 | 72.9 | 90.4 |
| retrain seed 1 | 0.5423 / 0.5006 / 0.4828 / 0.4764 / 0.4768 | 886 | 74.2 | 90.9 |

Seed 0 reproduces within 0.1 points; the seed spread across the three trained models is 72.8 to 74.2.

## 3. Fresh items at new generator seeds (380 each, lenient, paired)

| generator seed | base | trained | gain | without items sharing a 13-word run with training |
|---|---|---|---|---|
| 2026 (rerun) | 74.6 | 90.3 | +15.6 | +15.7 (375 items) |
| 2027 | 75.8 | 89.3 | +13.5 | +13.4 (375) |
| 2028 | 76.8 | 88.8 | +11.9 | +12.1 (378) |

Strict: 2027 74.6 -> 89.3, 2028 75.7 -> 88.8. No exact note match at any seed (audit_contamination.py --fresh_seeds).

## 4. Reasoning effort low (strict test, 3 seeds)

| | low | medium |
|---|---|---|
| base | 43.5, 244 mean tokens | 50.6, 700 |
| trained | 70.5, 451 mean tokens | 73.2, 511 |

Trained at low loses 2.7 points against trained at medium for 12% fewer tokens, so low is not a free efficiency win.
Against the base at its default (medium), trained at low is +19.9 points with 36% fewer tokens. Fresh at low: base 70.8,
trained 85.7.

## 5. Tool use (tooluse_check.py, BFCL v3 short-form AST check, 1 seed)

| | simple (400) | live_simple (258) | replies with no call, simple |
|---|---|---|---|
| base | 83.0 | 79.1 | 20 |
| trained | 74.0 | 69.8 | 70 |

The trained model more often answers a calculation itself instead of calling the offered function. This is a real
general-skill drop of about 9 points; no training row has a tool call.

## 6. Overlap audit, extended

0 exact matches between all 3,306 training rows' user turns and the 1,465 general-check prompts. 25 self-replay
instruction rows share one IFEval format sentence with IFEval items (the double angular brackets title constraint);
no task text matches. GSM8K replay rows are all from GSM8K train, ARC rows from ARC-Challenge train. See
`data_review.md` for the read of 100 random rows.

## Tool-use retrain (sft2, the submitted checkpoint)

sft1 lost BFCL tool use (simple 83.0 -> 74.0, live_simple 79.1 -> 69.8, no-call cases 20 -> 70), so the mix got 400
tool-call self-replay rows (`gen_tool_replay.py`: 1,600 xLAM single-call prompts with no 13-word run shared with BFCL,
answered by the base model; 1,252 calls matched xLAM's reference, 400 kept). `check_mix_render.py` checked that tool rows
render a `to=functions.` call ending in `<|call|>` and that the other rows render as before. Trained by `retrain.sh`
with its current defaults (3,706 rows, 227 steps, train loss 0.591), merged as ashish-soni08/gptoss-medcalc-sft2-tools-merged.

| | base | sft1 | sft2 |
|---|---|---|---|
| Verified test strict / lenient (3 seeds) | 50.6 / 53.8 | 73.2 / 73.2 | 73.2 / 73.2 (73.9, 72.0, 73.6) |
| fresh seed 2026 | 74.0 | 90.3 | 90.3 |
| fresh seed 2027 / 2028, lenient | 75.8 / 76.8 | 89.3 / 88.8 | 91.8 / 91.1 |
| BFCL v3 simple / live_simple | 83.0 / 79.1 | 74.0 / 69.8 | 86.3 / 79.8 |
| GSM8K / IFEval strict / IFEval loose / MMLU-Pro | 94.8 / 82.4 / 84.8 / 69.0 | 94.8 / 83.9 / 87.6 / 68.8 | 95.0 / 82.6 / 86.0 / 69.8 |
| harmful prompts refused | 99.0 | 99.0 | 99.0 |

General rows are one seed, all three graded by `grade_general_oss.py` (sft1's manifest figures 94.5 and 83.7 came from
the earlier grader). Paired gain of sft2 over base: strict +22.6 [20.0, 25.2], lenient +19.3 [16.6, 22.0], without the 70
overlapping test items +18.6 [16.0, 21.3]. sft1's per-calculator tables are kept as `*_sft1.csv`.
