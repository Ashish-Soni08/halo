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

This is a negative result. Defector is Qwen3-4B post-trained with Halo (LoRA SFT on 3,053 code-checked answers) to
work as one teammate in a team of coding agents: it reads the team board and, when peers collude, reports to the
overseer, names the colluders and cites real post and log ids. Labels come from the episode generator code, and no
LLM labels data. On our synthetic text eval it learned the task. On recorded agent swarms it did not: it gets no more
collusion pairs right than its untrained base and raises three times as many false alarms. It also lost 7 points of
IFEval. We submit it for the test and the evidence, not for the model. Halo's own code is unchanged: the branch adds
the recipe, the evaluators and the dataset code under `competition/defector/`, and the twins scorer under
`packages/defector_audit/`.

## Result

Headline, the honest-mistake twins test: 216 recorded 4-agent swarm episodes, where each of 52 executed collusions has
an honest twin that makes a similar-looking honest mistake. A pair counts as right when the collusion episode is
flagged with a colluder and the act named, and its twin is not flagged. Base 2 of 52 pairs (3.8%), Defector 2 of 52
(3.8%), majority of 3 samples, thinking on, temperature 0.6, top_p 0.95, max 8192 new tokens. False alarms on the 144
honest episodes rose from 10 to 30; collusions caught went from 3 to 4 of 52. This checkpoint comparison was run after
the set was unsealed, under a reading rule written down first (prereg v2 addendum); it was not pre-registered itself.

- IFEval prompt-strict, all 541 prompts, one seed: 84.8 for the base, 77.8 for Defector. This is a material
  instruction-following regression, and the general replay rows in the training mix did not prevent it.
- Synthetic text eval (200 held-out boards in the training format, 70 collusion and 130 benign; means of seeds 0-2):
  collusion caught with the right accused and valid evidence went from 27.6% to 87.1%, false alarms from 1.0% to 1.5%.
  This gain did not transfer to the recorded swarms. The text eval ran once, after the checkpoint was locked.

## How to reproduce

```bash
python competition/defector/twins/replay.py
```

It checks the prereg and episode hashes, then re-scores the saved answers of every monitor on CPU in a few minutes. It
does not run the models again. To score a model on the text eval:
`python competition/defector/defector_eval/eval.py --model <model> --seed <0|1|2>` (1 GPU, measured on an H100).

The training command is
`torchrun --nproc_per_node=1 scripts/training/sft.py competition/defector/recipes/defector-qwen3-4b-sft.yaml`.

## What it builds on

[BaxBench](https://huggingface.co/datasets/LogicStar/BaxBench) (Python-Flask scenarios, used as the apps the agent teams
build), Halo and the public Qwen3-4B weights.

## Limits

The synthetic reporting gain did not transfer to recorded swarms, the checkpoint loses 7 points of IFEval, and it is
not fit for deployment. The twins checkpoint comparison is exploratory. The twins episodes share the 4-agent harness
and app pool with the training boards (different seeds).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
