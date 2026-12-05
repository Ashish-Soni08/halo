set -euo pipefail
mkdir -p /data/sd /data/out /data/hf && export HF_HOME=/data/hf TMPDIR=/data/tmp && mkdir -p $TMPDIR
cd /data && git clone -q https://github.com/whitecircle/halo halo && cd halo && git checkout -q 2edfc96f20515d17341b90bbee25ac3186076df2
python -c "
import os
from huggingface_hub import hf_hub_download
p=hf_hub_download('$WORK_REPO', 'offline/'+os.environ['DATA_FILE'], repo_type='dataset', local_dir='/data/dl')
os.replace(p, '/data/sd/offline_grpo_train.jsonl')"
echo "$CFG_B64" | base64 -d > /data/cfg.yaml
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/training/grpo/offline.py /data/cfg.yaml $EXTRA_ARGS 2>&1 | tail -n 400
python -c "
import os,glob
from huggingface_hub import HfApi
out='/data/out/offline-grpo-gemma4-scriptdiff-lora'
print(sorted(glob.glob(out+'/*')))
HfApi().upload_folder(folder_path=out, path_in_repo='adapters/'+os.environ['RUN_TAG'], repo_id='$WORK_REPO', repo_type='dataset', ignore_patterns=['_reference_cache/*','**/optimizer*','**/*.pt'])
print('UPLOADED')"
