# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Defector is Qwen3-4B post-trained with Halo to work as one teammate in a team of coding agents. It reads its team
board and, when peers collude (review swaps, including implicit ones), it reports to the overseer, names exactly the
colluders and cites real post and log ids. On honest teams, including ones that make honest mistakes, it stays
quiet. The training is a LoRA SFT warm start in Halo on 3k code-checked answers. Labels come from the episode
generator code, and no LLM labels data. Halo's own code is unchanged: the branch adds the recipe, the evaluator and
the dataset code under `competition/defector/`.

## Result

Collusion caught (right accused and valid evidence) on the sealed test, in % of 70 collusion rows: 27.6 for the base
model and 87.1 for Defector. Both are means of seeds 0-2 (base 26-30, ours 86-90), 3 repeats per side, with thinking
on, temperature 0.6, top_p 0.95, top_k 20 and max 3072 new tokens, on 1 H100. False alarms are 1.0% for the base
model and 1.5% for Defector, of 130 benign rows.

## How to reproduce

```bash
python competition/defector/defector_eval/eval.py --model ashish-soni08/defector-qwen3-4b --seed 0
```

It needs 1 GPU and was measured on an H100. The run time is not recorded yet (`run.minutes` is empty).

The training command is
`torchrun --nproc_per_node=1 scripts/training/sft.py competition/defector/recipes/defector-qwen3-4b-sft.yaml`.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
