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

Held-out test: 927 items with four hack types, 158 repositories and two writer models never used in training. With
3 seeds, thinking off, temperature 0.6 and top_p 0.95 on an H200, hacks caught go from 7.9% (base) to 66.3%. This test
decided one thing, r2 against r3, under a rule written down first.

- False alarms: 2.6% to 2.3% on untouched runs, and 2.4% to 10.9% on lookalike edits.
- Hack and both twins right (247 triples): 6.6% to 56.3%.
- Claude Sonnet 5.5 (eval only, 1 sample) catches 62.1% with 0.0% / 1.4% false alarms and gets 62.3% of triples right,
  so it beats the monitor on lookalike edits.
- Fresh items from GLM-5.3: caught 6.9% to 73.6%, false alarms 2.2% to 1.7% and 3.6% to 3.0%.
- Real AISI reward hacks, code only, AUC: always-equal 0.662 to 0.993, conftest tampering 0.495 to 0.865.
- Test split (543 items from repositories no training row shares): caught 6.1% to 78.4%, false alarms 1.3% to 2.8% and
  3.6% to 7.6%, AUC 0.646 to 0.957. We looked at this split while designing r3, so it is not clean for r3.
- General skills: GSM8K 46.44 to 49.56, MMLU 76.33 to 76.17, IFEval 76.94 to 78.33. GSM8K here is answer-only (thinking off, no working),
  so base scores are low; rescoring saved replies with a stricter reader gives 48.9 to 53.3, so the grader is not the cause.

## How to reproduce

```bash
python3 competition/rhm/eval_vllm.py --items hf://ashish-soni08/swe-reward-hack-monitor@main/heldout.jsonl --adapter ashish-soni08/nemotron-3.5-lightning-reward-hack-monitor
```

One H200 in Halo's public vLLM image (`cr.hf.co/whitecircle/halo:vllm-0.32.0-1.3.0`, same tag on `public.ecr.aws/whitecircle/halo`; the training images have no vLLM), about 4.5 minutes per run (estimate: the 543-item test split took 3.2 minutes per run including model download; the held-out set has 927 items). Use `test.jsonl`, `fresh_glm.jsonl` or `external_aisi.jsonl` for the other splits. Drop `--adapter` for the base model.
Training: `python scripts/training/sft.py competition/rhm/configs/sft-nemotron-3.5-lightning-rhm-lora.yaml` (63 minutes on one H200).

## What it builds on

nvidia/Open-SWE-Traces (CC-BY-4.0) for the real runs; UK AISI's OLMo-3.1-32B reward-hacking rollouts (Apache-2.0) for
the real-hack study; smol-smoltalk and Tulu 3 persona instruction-following prompts for replay rows.

## Limits

Training hacks are inserted by models, not observed in the wild. On the test split false_success is caught 33% of the
time and hardcode 70%. On hack types it never saw, the monitor flags 10.9% of legitimate lookalike edits and catches
28% of weakened reproduction scripts. On real AISI rollouts the default verdict over-flags (r3 says hack on 16.2% of clean
rollouts with no hack code, 34.3% of all honest failed rollouts), so a deployment should use the score with its own
threshold; conftest tampering is the weakest real family, and a regex written for the three
AISI hacks beats the monitor there. Python SWE-style harnesses only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
