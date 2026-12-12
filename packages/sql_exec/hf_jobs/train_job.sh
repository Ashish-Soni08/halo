set -euo pipefail
mkdir -p /data/out /data/hf /data/tmp && export HF_HOME=/data/hf TMPDIR=/data/tmp HF_DATASETS_CACHE=/data/hf/datasets HALO_DATA_ROOT=/data
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data && git clone -q https://github.com/whitecircle/halo halo && cd halo && git checkout -q 2edfc96f20515d17341b90bbee25ac3186076df2
export PYTHONPATH=/data/halo
python -c "
from huggingface_hub import hf_hub_download, snapshot_download
import shutil
shutil.copy(hf_hub_download('ashish-soni08/ministral-sql-exec-work','round2/'+'$ROWS',repo_type='dataset'),'/data/rows.jsonl')
snapshot_download('ashish-soni08/ministral-3-8b-sql-exec-lora', local_dir='/data/c80')"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/after_training/merge_peft_adapters.py --adapter_dir /data/c80 --output_dir /data/merged 2>&1 | tail -n 20
ls -la /data/merged
for run in $RUNS; do
  name=${run%%:*}; rest=${run#*:}; lr=${rest%%,*}; kl=${rest#*,}
  echo "$CFG_B64" | base64 -d | sed -e "s/@LR@/$lr/" -e "s/@KL@/$kl/" -e "s#@OUT@#/data/out/$name#" > /data/$name.yaml
  cat /data/$name.yaml
  torchrun --nproc_per_node=1 scripts/training/grpo/offline.py /data/$name.yaml > /data/out/$name.log 2>&1 || { tail -n 80 /data/out/$name.log; exit 1; }
  tail -n 5 /data/out/$name.log
  python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/data/out', path_in_repo='round2/train', repo_id='ashish-soni08/ministral-sql-exec-work', repo_type='dataset',
  allow_patterns=['$name.log','$name/checkpoint-*/adapter_*','$name/checkpoint-*/trainer_state.json'])
print('UPLOADED $name')"
done
