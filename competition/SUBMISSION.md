# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: firecrawl (found the new npm campaigns in dataset v0.2.0; see `partner.used` in submission.yaml)
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-gemma-scriptdiff

## What changed and why

ScriptDiff Triage ([`packages/scriptdiff_triage`](../packages/scriptdiff_triage/README.md)) is a defensive task: read the diff of an npm release against its last good release and say whether it is a supply-chain hijack, what to do (no action, escalate, quarantine), which hunks carry the harm, which hosts it talks to and what it does. The reward is computed from labels alone. We sampled 24 replies per train item from Gemma 4 26B-A4B, graded them, and trained a rank-64 LoRA on the attention projections with Halo's stock offline GRPO on one H200 ([recipe](../examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-scriptdiff-lora.yaml)). A floor on negative log-probabilities (`min_log_prob: -1.0`) was what made it work: without it the policy learned to repeat a token until its reply no longer parsed.

## Result

Skill over allow-all on the 756-item eval split (campaigns first seen in 2026, held out by campaign; 0 means letting every release through, 1 is perfect): **0.673 base, 0.795 trained**. Mean of eval seeds 0, 1 and 2 at temperature 0.6, top_p 0.95, one reply per item, bf16 vLLM on one RTX 6000 PRO; training seed 42.

| Measure | Base | Trained |
| --- | ---: | ---: |
| Skill over allow-all, seeds 0-2 (stdev 0.002 both) | 0.673 | 0.795 |
| Skill over allow-all, greedy | 0.680 | 0.798 |
| Malicious releases caught | 0.887 | 0.841 |
| Malicious releases quarantined | 0.817 | 0.810 |
| False quarantine rate | 0.009 | 0.004 |
| False escalation rate | 0.065 | 0.011 |
| Answers that parse | 1.000 | 1.000 |
| Mean reward | 0.880 | 0.925 |

## How to reproduce

```bash
python packages/scriptdiff_triage/scripts/eval_vllm.py --adapter ashish-soni08/gemma-4-26b-a4b-scriptdiff-lora
```

One RTX 6000 PRO (96 GB), about 15 minutes for three seeds, in an image with vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`). Leave out `--adapter` to score the base model. Training: `python scripts/training/grpo/offline.py examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-scriptdiff-lora.yaml --seed=42` on one H200 in the Halo Hopper image, with the graded rows from [`ashish-soni08/scriptdiff-gemma-offline-grpo`](https://huggingface.co/datasets/ashish-soni08/scriptdiff-gemma-offline-grpo) at `/data/sd/offline_grpo_train.jsonl`.

## What it builds on

- Datadog's [malicious-software-packages-dataset](https://github.com/DataDog/malicious-software-packages-dataset) (Apache-2.0): the hijacked npm releases behind the malicious items.

## Limits

- The trained model catches fewer malicious releases than the base (0.841 against 0.887). It gives up some escalations of real hijacks for far fewer escalations of benign releases.
- The bootstrap interval on skill is wide because the eval holds 15 campaigns. There is one training seed.
- npm only, one answer per diff; the model never installs or runs anything.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
