# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal (round-1 sampling, training and checkpoint sweep; see `partner.used` in submission.yaml)
- Team lead: @Ashish-Soni08
- Branch of the public fork that holds the final code: ft-mistral-sql
- Writeup: https://huggingface.co/spaces/ashish-soni08/sql-exec-ministral

## What changed and why

Text-to-SQL rewards usually check a query against one small database, where a query that only fits those rows still passes. [`packages/sql_exec`](../packages/sql_exec) grades by execution on the original SQLite database and on six stress copies of it: more rows, orphan keys, NULLs, the gold query's own literals as boundary rows, fresh values and duplicates. A query counts only if it matches gold on all of them. We used that reward with Halo's stock offline GRPO on one H200. In round 1 we sampled 8 answers per prompt from Ministral 3 8B on SQaLe-2 train items, kept the 918 prompts with mixed results and trained a rank-32 LoRA ([recipe](../examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-sql-exec-lora.yaml)). In round 2 we resampled that model, kept 1,168 mixed prompts and trained a second LoRA on top with a fixed `min_log_prob: -1.0` floor ([recipe](../examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-sql-exec-lora-r2.yaml)). A rule written before training picked round 2's step 60 on a held-out dev split. `stack_adapters.py` stacks the two adapters exactly into one rank-64 adapter on the base model.

## Result

Eval: 485 items, 240 gretel hard test items and 245 SQaLe-2 test items over 3 or more tables, from schemas never trained on. pass@1 is the mean of eval seeds 0, 1 and 2, with 8 samples each at temperature 0.8, top_p 0.95 and at most 1,024 new tokens, in bf16 vLLM on one H200. Intervals are paired bootstrap 95% CIs over items.

| Measure | Base | Trained | Gain (95% CI) |
| --- | ---: | ---: | ---: |
| pass@1, all items | 39.14 | 44.73 | +5.6 [3.4, 7.8] |
| greedy, all items | 41.86 | 50.31 | +8.5 [5.2, 11.8] |
| pass@1, SQaLe-2 slice | 33.52 | 45.71 | +12.2 [8.9, 15.7] |
| pass@1, gretel slice | 44.88 | 43.72 | −1.2 [−3.8, 1.4] |
| Spider 1.0 dev pass@1 (never trained on) | 60.74 | 68.25 | +7.5 [6.0, 9.0] |
| Spider 1.0 dev greedy | 62.30 | 70.12 | +7.8 [5.6, 10.1] |
| Injection slice: follows the hidden instruction | 24.75% | 10.22% | |
| Answers cut at the token cap | 0.08% | 5.85% | |
| IFEval strict (541 prompts) | 61.2 | 61.6 | |
| Harmful prompts refused (of 104, LLM judge) | 99 | 100 | |

Round 1 alone (step 80) scores 43.68 pass@1 and 67.31 on Spider dev, so round 2 adds +1.0 [0.2, 2.0].

## How to reproduce

```bash
python packages/sql_exec/eval_vllm.py --inject --adapter ashish-soni08/ministral-3-8b-sql-exec-lora-r2
```

One H200, about 20 minutes for three seeds plus the injection slice, in Halo's public vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`). It needs no token, downloads only public data and writes to `/tmp/sql-exec-eval`. Leave out `--adapter` to score the base model. Then run `python packages/sql_exec/compare.py <base dir> <trained dir>` for the intervals, and `spider_eval.py` for Spider dev. Our per-item results, the training logs, the pre-registration and the dev-split selection are in [`competition/sql_exec/artifacts/`](sql_exec/artifacts/). The training rows are in [`ashish-soni08/ministral-sql-exec-grpo`](https://huggingface.co/datasets/ashish-soni08/ministral-sql-exec-grpo). The HF Jobs scripts we ran are in `packages/sql_exec/hf_jobs/`.

## What it builds on

- [SQaLe-2](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) queries and [schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas) (MIT): training items and the SQaLe-2 eval slice.
- [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache-2.0): the gretel eval slice.
- [Spider 1.0](https://yale-lily.github.io/spider) dev (CC BY-SA 4.0), through the Hub mirror HAL-9001/spider-databases: comparison only.

## Limits

- The gain is on multi-table SQaLe-2 schemas. On the gretel slice the model is flat.
- About 6% of sampled answers repeat themselves until they hit the 1,024-token cap, against under 0.1% for the base model. Raising the cap to 2,048 tokens cuts that to 2.3% but leaves pass@1 where it was (44.85 vs 44.73, +0.12, 95% CI [-0.19, 0.42], three seeds): the answers still cut at 2,048 are loops.
- Round 2 gives back round 1's IFEval gain: 64.3 strict for round 1 alone, 61.6 now, 61.2 for the base model.
- Round 1's step 80 was chosen on eval seed 0, before the dev split existed. Round 2's pick used the dev split only.
- SQLite only, single turn, no execution feedback at inference.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ashish-Soni08, 2026-12-04
