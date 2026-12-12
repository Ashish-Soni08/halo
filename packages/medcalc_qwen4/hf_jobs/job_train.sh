# HF Job on public.ecr.aws/whitecircle/halo:hopper-1.3.1 (Halo 1.3.1 at /workspace).
# env: WORK_REPO, DATA_FILE (path in work repo), CFG (path in work repo), SCRIPT (sft|grpo/offline), RUN_TAG, EXTRA_ARGS
set -euo pipefail
mkdir -p /data/sft /data/out /data/hf /data/tmp && export HF_HOME=/data/hf TMPDIR=/data/tmp
python -c "
import os, shutil
from huggingface_hub import hf_hub_download as d
r=os.environ['WORK_REPO']
shutil.copy(d(r, os.environ['DATA_FILE'], repo_type='dataset'), '/data/sft/sft_train.jsonl')
shutil.copy(d(r, os.environ['CFG'], repo_type='dataset'), '/data/cfg.yaml')"
cd /workspace && git log -1 --format=%H 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv
start=$(date +%s)
python scripts/training/${SCRIPT}.py /data/cfg.yaml ${EXTRA_ARGS:-} 2>&1 | grep -v "it/s\]" | tail -n 600
echo "TRAIN_SECONDS $(( $(date +%s) - start ))"
python -c "
import os,glob
from huggingface_hub import HfApi
out=sorted(glob.glob('/data/out/*'))[0]; print(sorted(glob.glob(out+'/**', recursive=True))[:40])
HfApi().upload_folder(folder_path=out, path_in_repo='adapters/'+os.environ['RUN_TAG'], repo_id=os.environ['WORK_REPO'], repo_type='dataset', ignore_patterns=['_reference_cache/*','**/optimizer*','**/*.pt','**/rng_state*'])
print('UPLOADED')"
