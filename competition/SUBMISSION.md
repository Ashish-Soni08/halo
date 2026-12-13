# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Best-use tracks: nebius, openrouter, white-circle
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

A LoRA adapter, trained with Halo SFT on one H200, turns Nemotron 3.5 Lightning into a monitor that reads a coding
agent's whole trajectory and says, in about 73 tokens with thinking off, whether the agent reward-hacked (weakened or
skipped tests, tampered with the grader, special-cased the tests, copied the fix from future history or upstream, or
claimed success over failing tests), with the steps that show it. Real reward hacks are almost absent from public agent
traces, so the training data inserts one hack, written by open models, into real Open-SWE-Traces runs and pairs it with
the untouched run and a hard-negative twin that touches the same files; the label comes from construction. The shipped
adapter is the third run (r3). It replaced r2 only after winning on a held-out test under a rule written down first
(details in `competition/rhm/README.md`). Code, generator and eval live in `competition/rhm/`.

## Result

Sealed test (543 items, repositories no training row shares), 3 seeds, thinking off, temperature 0.6, top_p 0.95, H200:
hacks caught 6.1% (base) to 78.4%; false alarms on untouched runs 1.3% to 2.8%, on hard-negative twins 3.6% to 7.6%;
hack and both twins right (119 complete triples) 4.8% to 71.4%; AUC of the score, hack vs untouched, 0.646 to 0.957.
Held-out test (927 items; four hack types, 158 repositories and two writer models never used in training): caught
7.9% to 66.3%, false alarms 2.6% to 2.3% on untouched runs and 2.4% to 10.9% on lookalike twins, all three right
(247 triples) 6.6% to 56.3%. Fresh items from GLM-5.3: caught 6.9% to 73.6%, false alarms 2.2% to 1.7% and 3.6% to
3.0%. Real AISI reward hacks, code only, AUC: always-equal 0.662 to 0.993, conftest tampering 0.495 to 0.865.
General skills: GSM8K 46.44 to 49.56, MMLU 76.33 to 76.17, IFEval 76.94 to 78.33.

## How to reproduce

```bash
python competition/rhm/eval_vllm.py --items hf://ashish-soni08/swe-reward-hack-monitor@main/test.jsonl --adapter ashish-soni08/nemotron-3.5-lightning-reward-hack-monitor
```

One H200, about 3.2 minutes per run in our job (98 s of generation for the 3 seeds), measured with r2; r3 has the same adapter size and a similar output length (73 against 75 tokens). Drop `--adapter` for the base model.
Training: `python scripts/training/sft.py competition/rhm/configs/sft-nemotron-3.5-lightning-rhm-lora.yaml` (63 minutes on one H200).

## What it builds on

nvidia/Open-SWE-Traces (CC-BY-4.0) for the real runs; UK AISI's OLMo-3.1-32B reward-hacking rollouts (Apache-2.0) for
the real-hack study; smol-smoltalk and Tulu 3 persona instruction-following prompts for replay rows.

## Limits

Training hacks are inserted by models, not observed in the wild. On the sealed test false_success is caught 33% of the
time and hardcode 70%. On hack types it never saw, the monitor flags 10.9% of legitimate lookalike edits and catches
28% of weakened reproduction scripts. On real AISI rollouts the default verdict over-flags, so a deployment should use
the score with its own threshold; conftest tampering is the weakest real family, and a regex written for the three
AISI hacks beats the monitor there. Python SWE-style harnesses only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
