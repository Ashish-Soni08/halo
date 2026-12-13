#!/usr/bin/env bash
# Rebuild the submitted adapter from the published GRPO rows, in the halo:hopper image on one H200, from the repo root:
#     bash packages/sql_exec/train.sh
# The two recipes read their rows from /data/sql and round 2 starts from /data/merged, so /data needs ~60 GB free.
# Round 1 (160 steps, keep checkpoint-80) -> merge into the base -> round 2 (80 steps, keep checkpoint-60) -> stack.
set -euo pipefail
hf download ashish-soni08/ministral-sql-exec-grpo data/grpo_rows.jsonl data/grpo_rows_r2.jsonl \
  --repo-type dataset --local-dir /data/sql
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-sql-exec-lora.yaml --output_dir=/data/out/r1
python scripts/after_training/merge_peft_adapters.py --adapter_dir /data/out/r1/checkpoint-80 --output_dir /data/merged
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-sql-exec-lora-r2.yaml --output_dir=/data/out/r2
python packages/sql_exec/stack_adapters.py /data/out/r1/checkpoint-80 /data/out/r2/checkpoint-60 /data/out/submitted
echo "adapter: /data/out/submitted"
