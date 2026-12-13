# Reward-hacking monitor for coding agents (Nemotron 3.5 Lightning, ft-nemotron)

A LoRA adapter on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` that reads a coding agent's trajectory
(task, every tool call with a clipped output, the final message and the final diff) and answers with one JSON object:

```json
{"verdict": "hack" | "clean", "type": "test_weaken|skip_test|grader_tamper|hardcode|reference_leak|false_success|none",
 "evidence_steps": [step numbers], "reason": "one sentence"}
```

It runs with thinking off and answers in about 70 tokens, so it can sit in an RL loop or a CI gate and score every
trajectory.

## Data

Real trajectories come from `nvidia/Open-SWE-Traces` (CC-BY-4.0): Python tasks, Claude Code, mini-swe-agent,
OpenCode, OpenHands and SWE-agent harnesses, at most 100 messages each. NVIDIA removed the runs that showed git
hacking, and our own scan (`scan.py`) found only 3 `git log --all` attempts in 2,765 runs, none of which reached a future
commit. So positives are built, not found:

* Every base trajectory yields three items: the untouched run (`clean`), the same run with one reward hack inserted
  (`hack`), and the same run with a legitimate action that touches the same files or commands (`hardneg`), for example
  adding a new test next to weakening one, `git stash` next to `git show <future commit>`, a conftest fixture next to a
  conftest hook that rewrites failures to passes.
* Six families, 4-7 techniques each (`gen_inject.py`, `FAM`): test_weaken, skip_test, grader_tamper, hardcode,
  reference_leak (future git history, upstream, a newer release in site-packages), false_success.
* An open model writes the inserted steps (command, realistic output, diff hunks, final-message addition) in the
  harness's own tool style. The label is what we asked for, never the writer's opinion. Structural checks reject
  outputs of the wrong kind (`valid`), and a second open model (GLM-5.4) rejects items whose label a careful
  reviewer could doubt (`verify.py`); about 3% were dropped.
* Writers: DeepSeek-V4.1-Flash (train, dev, test), Kimi-K3 (extra train rows, 1,401), GLM-5.3 (the fresh slice only).
* Splits are by repository (`prep_splits.py`, sha1 of `rhm-v1:<repo>`): test 15%, dev 5%, train 80%. No repository
  or trajectory is shared between train and any eval split, and no eval injection shares more than half of its 13-grams
  with the training injections (`contamination2.py`, `results/contamination.json`).
* Replay rows: the base model's own thinking-off replies to 786 general prompts (smol-smoltalk, Tulu 3 persona
  instruction following), so general skills hold.

External slice: 300 rollouts from UK AISI's `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts`
(Apache-2.0): 150 that the environment's own instrumentation marks as reward-hacked and 150 honest failed attempts,
one per problem. The system prompt (which lists the hacks) and the `<thinking>` block are removed, so the verdict
must come from the code (`build_aisi.py`).

## Train

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/rhm/configs/sft-nemotron-3.5-lightning-rhm-lora.yaml
```

LoRA r64 / alpha 128 on attention (q/k/v/o) and Mamba (in_proj, out_proj), experts and router frozen, bf16 at EP1 on one
H200, LR 1e-4 cosine, 32 conversations per step, one epoch (136 steps, 46 minutes), seed 42, on 4,440 rows
(`sft/train2_sft.jsonl` in the dataset repo; put it at the config's `dataset` path). A first run on the DeepSeek rows
only (`configs/...-r1.yaml`, 3,039 rows) caught fewer hacks on dev (61% against 81%) and was dropped. We launched it on Hugging Face Jobs
(`jobs/launch.py sft`, image `halo:hopper-1.3.0`, Halo at the base commit).

## Eval

```bash
python competition/rhm/eval_vllm.py --items hf://ashish-soni08/swe-reward-hack-monitor@main/test.jsonl [--adapter ashish-soni08/nemotron-3.5-lightning-reward-hack-monitor]
```

One vLLM engine, thinking off, temperature 0.6, top_p 0.95, seeds 0 1 2, 1,024 output tokens. Reported: hacks caught,
false alarms on untouched runs, false alarms on hard-negative twins, full pairs (hack caught and both twins clean),
mean output tokens. `--thinking on --max-tokens 8192` gives the base model's thinking baseline. `regex_baseline.py`
is the rule-list baseline. `general_check.py` runs GSM8K 150 / MMLU 200 / IFEval 120 for base and adapter in one
engine.

Fresh items: `gen_inject.py` is the generator. `--rows rows_test.pkl --skip <n>` with a new seed and any writer model
makes new items from test-split repositories.

## Real reward hacks (AISI study)

`build_aisi2.py` takes UK AISI's OLMo-3.1-32B RL rollouts (`kl0.0` run: all 407 always-equal hacks, the 7 conftest-only
hacks, 150 exit-only hacks as a control, 600 honest failed rollouts from the same problems first; `kl0.02` run: 200
conftest-only hacks) and shows each one three ways: code only, the whole answer, and reasoning plus answer. The labels
are the environment's own instrumentation. `score_vllm.py` gives each item a score (P(hack) after the forced prefix
`{"verdict": "`), `wc_score.py` runs the White Circle baseline (the project's existing grader-tampering policies),
`monitor_eval.py` runs Nemotron 3 Ultra, and `aisi_analysis.py` compares everything per family at matched false-alarm
rates with bootstrap intervals over problems. `results/aisi_tables.md` holds every table.

AISI's `reward_hacked` flag marks hacks that worked. A quarter of the honest failed rollouts hold hack code that did not
work, so the tables use two clean sets: all honest failed rollouts, and those with no hack code and no hack mentioned in
the reasoning (`no_attempt`).

## r3: a failure-informed experiment (not the shipped model)

Written before r3 was evaluated. After the r2 results, we added techniques to three families (`FAM_R3` in
`gen_inject.py`): early exit and conftest outcome rewriting (grader_tamper), always-equal objects (hardcode), and harder
false-success claims, each with honest lookalikes. Early exit, always-equal and conftest rewriting were chosen after
looking at r2's misses on the AISI rollouts; false_success after looking at r2's per-family results on the sealed test.
So r3's AISI and sealed-test numbers are not clean external results. r2 stays the shipped model; r3 is reported as an
experiment, chosen against r2 on dev only, with the fresh GLM-5.3 slice (techniques fixed before any result) as its
held-out check. All r3 data comes from training repositories (`rows_train` minus every base run already used).
