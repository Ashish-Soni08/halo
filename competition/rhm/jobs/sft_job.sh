set -euo pipefail
mkdir -p /data/out /data/hf /data/tmp && export HF_HOME=/data/hf TMPDIR=/data/tmp
cd /data && git clone -q https://github.com/whitecircle/halo halo && cd halo && git checkout -q 2edfc96f20515d17341b90bbee25ac3186076df2
python -c "
import os
from huggingface_hub import hf_hub_download
p=hf_hub_download('$WORK_REPO', 'sft/'+os.environ['DATA_FILE'], repo_type='dataset', local_dir='/data/dl'); print(p)"
echo "$CFG_B64" | base64 -d > /data/cfg.yaml
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONPATH=/data/halo; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /data/cfg.yaml $EXTRA_ARGS 2>&1 | tail -n 300
python -c "
import os,glob
from huggingface_hub import HfApi
out='/data/out/run'
print(sorted(glob.glob(out+'/**',recursive=True))[:50])
HfApi().upload_folder(folder_path=out, path_in_repo='adapters/'+os.environ['RUN_TAG'], repo_id='$WORK_REPO', repo_type='dataset', ignore_patterns=['**/optimizer*','**/*.pt','**/rng_state*'])
print('UPLOADED')"
