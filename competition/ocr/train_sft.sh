# Retrain the OCR adapter from the repo root on one H200 (or H100 80GB) inside public.ecr.aws/whitecircle/halo:hopper-1.3.0:
#   bash competition/ocr/train_sft.sh
# Pulls the SFT rows (2,467, images inline) from the dataset repo; writes the adapter to /data/out/sft-muse-glimmer-30b-ocr-lora.
set -euo pipefail
mkdir -p /data/ocr /data/out
python -c "
from huggingface_hub import hf_hub_download
import shutil
shutil.copy(hf_hub_download('ashish-soni08/olmocr-glimmer-selfdistill','sft/sft_train.jsonl',repo_type='dataset'),'/data/ocr/sft_train.jsonl')"
# The image ships its own halo under /workspace; put this checkout first.
PYTHONPATH="$(pwd)" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py competition/ocr/sft-muse-glimmer-30b-ocr-lora.yaml --seed=42 --report_to=none
