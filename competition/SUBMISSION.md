# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: firecrawl (found the new npm campaigns in dataset v0.2.0; see `partner.used` in submission.yaml)
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-gemma-scriptdiff
- Writeup: https://huggingface.co/spaces/ashish-soni08/scriptdiff-gemma-triage

## What changed and why

ScriptDiff Triage ([`packages/scriptdiff_triage`](../packages/scriptdiff_triage/README.md)) is a defensive task: read the diff of an npm release against its last good release and say whether it is a supply-chain hijack, what to do (no action, escalate, quarantine), which hunks carry the harm, which hosts it talks to and what it does. The reward is computed from labels alone. We sampled 24 replies per train item from Gemma 4 26B-A4B, graded them, and trained a rank-64 LoRA on the attention projections with Halo's stock offline GRPO on one H200 ([recipe](../examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-scriptdiff-lora.yaml)). Setting a floor on negative log-probabilities (`min_log_prob: -1.0`, from -0.5) on the same training rows raised greedy skill from 0.739 to 0.798 and made every reply parse (the first round left 14 unparsed). We did not retry on-policy resampling, where replies had started looping on one token, with that floor.

## Result

The adapter calls the same share of attacks malicious as the base model and raises far fewer alarms on benign releases. It is a false-alarm reduction, not a detection gain. Held-out eval split: 756 releases, 189 attacks from 15 campaigns first seen in 2026, held out by campaign. Each number is the mean of eval seeds 0, 1 and 2 at temperature 0.6, top_p 0.95, one reply per item, bf16 vLLM on one RTX 6000 PRO. Submitted adapter: training seed 42, trained on Dec 5 and chosen before seeds 1 and 2 existed (those were trained only to measure variance).

| Measure | Base | Trained (seed 42) |
| --- | ---: | ---: |
| **Any alarm on a benign release (suspicious or malicious), headline; lower is better** | 0.074 | 0.015 |
| Skill over allow-all (0 = let everything through, 1 = perfect) | 0.673 | 0.795 |
| Skill over allow-all, mean of training seeds 42, 1, 2 | 0.673 | 0.790 |
| Attacks called malicious | 0.817 | 0.810 |
| False escalation rate (benign called suspicious) | 0.065 | 0.011 |
| False quarantine rate | 0.009 | 0.004 |
| Attacks flagged (suspicious or malicious) | 0.887 | 0.841 |
| Answers that parse | 1.000 | 1.000 |
| Mean reward | 0.880 | 0.925 |

Campaign-clustered 95% intervals of the change (15 campaigns): benign alarms -5.7 points [-9.3, -3.1]; skill +0.117 [-0.011, +0.298], so the skill gain is not significant across campaigns, while the false-alarm cut is.

General checks: IFEval strict accuracy 89.8 base and 89.8 trained in one run, 89.8 and 89.5 in a second (541 prompts, one seed each). On AdvBench (104 harmful requests) base and trained each complied with 1.

The fall in flagged attacks is one campaign: 30 Mastra / easy-day-js releases whose diff only adds a dependency. Neither model ever calls them malicious; the base sometimes called them suspicious, the adapter almost never does.

## How to reproduce

```bash
python packages/scriptdiff_triage/scripts/eval_vllm.py --adapter ashish-soni08/gemma-4-26b-a4b-scriptdiff-lora
```

One RTX 6000 PRO (96 GB), about 15 minutes for three seeds, in Halo's public vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`, pinned as `vllm-0.32.0-1.3.0`). It needs no token, downloads only public data and writes to `/tmp/scriptdiff-eval`. Leave out `--adapter` to score the base model. Our per-seed results and the training log are in [`competition/scriptdiff/artifacts/`](scriptdiff/artifacts/). Training: `python scripts/training/grpo/offline.py examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-scriptdiff-lora.yaml --seed=42` on one H200 in the Halo Hopper image, with the graded rows from [`ashish-soni08/scriptdiff-gemma-offline-grpo`](https://huggingface.co/datasets/ashish-soni08/scriptdiff-gemma-offline-grpo) at `/data/sd/offline_grpo_train.jsonl`.

## Data audits

[`scriptdiff/AUDIT.md`](scriptdiff/AUDIT.md) has three audits, each with its script:
- exact and near-duplicate overlap between train and eval (none found);
- a Linkup Rewind search for each eval campaign as of the day before it was first seen (no mention found);
- a code check of 100 random training groups against the dataset and the reward (all pass).

## What it builds on

- Datadog's [malicious-software-packages-dataset](https://github.com/DataDog/malicious-software-packages-dataset) (Apache-2.0): the hijacked npm releases behind the malicious items.

## Limits

- Not a better detector: the gain is on benign releases. Reading one base reply and counting only its malicious verdicts (ignoring "suspicious") already gives 81.7% catch and 0.9% false alarms, close to the adapter's 81.0% and 0.4%. The adapter's edge is that its escalations can be acted on (false escalations 6.5% to 1.1%) and that it fills the evidence, host and behaviour fields better.
- Dependency-only attacks (31 eval items) are missed by both models, and the adapter no longer calls them suspicious. It must not be the only gate.
- 65 of the 189 eval attacks descend from Shai-Hulud worm campaigns that also appear in train. With 15 campaigns, the campaign-clustered interval on the skill gain touches zero; the false-alarm reduction's does not.
- npm only, one answer per diff; the model never installs or runs anything.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
