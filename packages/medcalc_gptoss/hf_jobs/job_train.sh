# HF Job on public.ecr.aws/whitecircle/halo:hopper-1.3.1 (Halo 1.3.1 at /workspace), one H200: train, merge, upload.
# env: DATA (file under data/ in the work repo), TAG (run name). The work repo holds data/, code/sft-gptoss-20b-medcalc-lora.yaml
# and code/gpt-oss-harmony-reasoning-content.jinja (copies of this package's files).
set -euo pipefail
mkdir -p /data/sft /data/out /data/hf /data/tmp && export HF_HOME=/data/hf TMPDIR=/data/tmp
R=ashish-soni08/gptoss-bakeoff-work
python -c "
import shutil
from huggingface_hub import hf_hub_download as d
R='$R'
shutil.copy(d(R,'data/$DATA',repo_type='dataset'),'/data/sft/sft_train.jsonl')
shutil.copy(d(R,'code/sft-gptoss-20b-medcalc-lora.yaml',repo_type='dataset'),'/data/cfg.yaml')
shutil.copy(d(R,'code/gpt-oss-harmony-reasoning-content.jinja',repo_type='dataset'),'/data/harmony.jinja')"
cd /workspace
cp /data/harmony.jinja jinja-templates/gpt-oss/gpt-oss-harmony-reasoning-content.jinja
grep -q segment_closer halo/data/completion_spans.py || { echo "image lacks the harmony masking fix (segment_closer)"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
start=$(date +%s)
python scripts/training/sft.py /data/cfg.yaml 2>&1 | grep -v "it/s\]"
echo "TRAIN_SECONDS $(( $(date +%s) - start ))"
AD=$(ls -d /data/out/oss-medcalc-sft/checkpoint-* | sort -V | tail -1)
python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='$AD', path_in_repo='adapters/$TAG', repo_id='$R', repo_type='dataset', ignore_patterns=['**/optimizer*','**/*.pt','**/rng_state*'])"
python scripts/after_training/merge_peft_adapters.py --adapter_dir $AD --output_dir /data/merged 2>&1 | tail -n 5
python -c "
from huggingface_hub import HfApi
a=HfApi(); r='ashish-soni08/gptoss-medcalc-$TAG-merged'
a.create_repo(r, private=True, exist_ok=True); a.upload_folder(folder_path='/data/merged', repo_id=r); print('MERGED UPLOADED', r)"
