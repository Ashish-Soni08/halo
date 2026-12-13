#!/usr/bin/env bash
# Retrain the MedCalc gpt-oss-20b LoRA from scratch and merge it, in one command, on the public Halo Hopper image
# (public.ecr.aws/whitecircle/halo:hopper-1.3.1), one H200, about 27 minutes. Run from anywhere in this checkout:
#
#   bash packages/medcalc_gptoss/retrain.sh            # seed 0, the submitted run
#   bash packages/medcalc_gptoss/retrain.sh 1 /data/r1  # another seed, another output folder
#
# The submitted checkpoint (gptoss-medcalc-sft2-tools-merged) was trained by this script with these defaults. The earlier
# checkpoint without tool rows (gptoss-medcalc-sft1-merged) comes from DATA_FILE=data/train.jsonl
# DATA_SHA256=e6e50eaec5233f32a0243c7586d7d23052916e92a36e082b41754f2a38e374c3
# CONFIG=packages/medcalc_gptoss/configs/sft-gptoss-20b-medcalc-lora.yaml.
#
# It downloads the published training file (checked against its sha256), trains with this package's config and the
# branch's harmony template, merges the adapter into the BF16 base and prints the eval command for the merged model.
# Eval runs on the vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1): eval_vllm.py --model <OUT>/merged.
set -euo pipefail
SEED=${1:-0}
OUT=${2:-/data/medcalc-retrain-s${SEED}}
DATA_REPO=${DATA_REPO:-ashish-soni08/gptoss-medcalc-sft}
DATA_FILE=${DATA_FILE:-data/train_tools.jsonl}
DATA_REVISION=${DATA_REVISION:-0d9d7011ca92383e7162c7ca2c6b283ac2d74fd5}  # pinned dataset commit; set main with another DATA_REPO
DATA_SHA256=${DATA_SHA256:-adf70e6473ca0a96d5f045ee8b172384ba1334df50e6589dd5fdab2f0ec6f260}
CONFIG=${CONFIG:-packages/medcalc_gptoss/configs/sft-gptoss-20b-medcalc-tools-lora.yaml}

cd "$(dirname "$0")/../.."
grep -q segment_closer halo/data/completion_spans.py || { echo "this Halo lacks the harmony masking fix (segment_closer); use hopper-1.3.1 or later"; exit 3; }
mkdir -p /data/sft "$OUT"

python - "$DATA_REPO" "$DATA_SHA256" "$DATA_FILE" "$DATA_REVISION" <<'EOF'
import hashlib, shutil, sys
from huggingface_hub import hf_hub_download
repo, want, name, rev = sys.argv[1:5]
p = hf_hub_download(repo, name, repo_type='dataset', revision=rev)
got = hashlib.sha256(open(p, 'rb').read()).hexdigest()
if got != want:
    sys.exit(f'training file sha256 {got} is not the submitted {want}')
shutil.copy(p, '/data/sft/sft_train.jsonl')
print('training file ok:', sum(1 for _ in open(p, encoding='utf-8')), 'rows')
EOF

nvidia-smi --query-gpu=name,memory.total --format=csv
start=$(date +%s)
python scripts/training/sft.py "$CONFIG" \
  --seed="$SEED" --output_dir="$OUT/train"
echo "TRAIN_SECONDS $(( $(date +%s) - start ))"

AD=$(ls -d "$OUT"/train/checkpoint-* | sort -V | tail -1)
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$AD" --output_dir "$OUT/merged"
echo "MERGED $OUT/merged (adapter $AD)"
echo "eval: python packages/medcalc_gptoss/eval_vllm.py --model $OUT/merged --out $OUT/eval"
