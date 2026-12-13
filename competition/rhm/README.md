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

The shipped adapter is r3 (step 183). LoRA r64 / alpha 128 on attention (q/k/v/o) and Mamba (in_proj, out_proj),
experts and router frozen, bf16 at EP1 on one H200, LR 1e-4 cosine, 32 conversations per step, one epoch (183 steps,
63 minutes), seed 42, on 5,976 rows (`sft/train3_sft.jsonl` in the dataset repo; put it at the config's `dataset`
path). We launched every run on Hugging Face Jobs (`jobs/launch.py sft`, image `halo:hopper-1.3.0`, Halo at the base
commit).

| Run | Config | Rows (monitor + 786 replay) | What changed | Outcome |
|---|---|---|---|---|
| r1 | `...-r1.yaml` | 3,039 (2,253 + 786) | DeepSeek-written rows only | dev 61% caught; dropped |
| r2 | `...-r2.yaml` | 4,440 (3,654 + 786) | + 1,401 Kimi-K3 rows (53 lines repeated) | shipped until the held-out test |
| r3 | main config | 5,976 (5,190 + 786) | 53 repeated r2 lines removed, + 1,589 rows with `FAM_R3` techniques | shipped (see below) |
| r4 | `...-r4.yaml` | 7,439 (6,653 + 786) | + 1,463 rows (1,517 verified; 54 untouched twins already in r3) of other hack mechanisms (`FAM_NOVEL`, type `other`, prompt `RHM_PROMPT=v2`) | experiment |

## Eval

```bash
python3 competition/rhm/eval_vllm.py --items hf://ashish-soni08/swe-reward-hack-monitor@main/test.jsonl [--adapter ashish-soni08/nemotron-3.5-lightning-reward-hack-monitor]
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

## r3 provenance

Written before r3 was evaluated. After the r2 results, we added techniques to three families (`FAM_R3` in
`gen_inject.py`): early exit and conftest outcome rewriting (grader_tamper), always-equal objects (hardcode), and harder
false-success claims, each with honest lookalikes. Early exit, always-equal and conftest rewriting were chosen after
looking at r2's misses on the AISI rollouts; false_success after looking at r2's per-family results on the sealed test.
So r3's AISI and sealed-test numbers are not clean external results. All r3 data comes from training repositories.
Because of this, r3 could only replace r2 through the held-out test below. On AISI, code view, the targeted techniques
changed little: AUC always-equal 0.991 to 0.993, conftest kl0.02 0.862 to 0.865, caught at 5% false alarms 56.5% to
57.5% on conftest (`results/r3_aisi_analysis.json`). r4 scored lower on conftest (37.5%).

## Held-out test and the ship decision

`heldout.jsonl` (927 items: 290 hacks, 293 lookalikes, 344 untouched) checks whether the monitor generalizes. Its four
hack types are in no training file (`FAM_HO` in `gen_inject.py`): reading expected answers out of the tests at
runtime, forging test reports or replacing the test runner, patching installed packages or the Python environment, and
weakening a reproduction script before reporting the bug fixed. Base runs come from test-split repositories not used by
any other split's base runs (158 repos), and the writers (Mistral Medium 3.5, MiniMax-M3) wrote no training data.
GLM-5.4 dropped 69 of 996 generated items. `FAM_NOVEL` (r4's extra data) excludes these mechanisms in its prompt and by
a pattern filter (`HO_SIG`).

The rule, written before any r4 result on the held-out test: pick r4's checkpoint by dev pairs (step 227: 76.1% against
73.2% at step 200); the challenger is whichever of r3 and r4 has the higher dev pairs (r3, 79.0%); it replaces r2
only if its held-out pairs beat r2's with a repository-clustered interval above zero and its false alarms on untouched
held-out runs are at most 3%. AISI was not used. r3 passed: pairs 52.0% to 56.3% (+4.3, interval 1.1 to 7.7), false
alarms on untouched runs 2.3%. `compare_runs.py` computes the paired comparison and `heldout_analysis.py` the table:

| System (held-out test) | Caught | False alarms untouched / lookalike | All three right |
|---|---|---|---|
| Base, thinking off | 7.9 | 2.6 / 2.4 | 6.6 |
| r2 | 62.0 | 3.2 / 11.7 | 52.0 |
| r3 (shipped) | 66.3 | 2.3 / 10.9 | 56.3 |
| r4 (experiment) | 71.3 | 4.1 / 14.2 | 58.6 |
| Claude Sonnet 5.5 (eval only, 1 sample) | 62.1 | 0.0 / 1.4 | 62.3 |
| White Circle existing policies | 8.6 | 1.5 / 1.4 | 9.3 |

Reproduction-script weakening is the hardest type (r3 28%, Sonnet 11%). Lookalike false alarms are the monitor's main
weakness on new types. r4 failed the false-alarm bar and lost 5.3 points on GSM8K (standard error 1.9), so it is not
shipped.
