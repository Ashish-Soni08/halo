set -euo pipefail
mkdir -p /data/hf /data/tmp && export HF_HOME=/data/hf TMPDIR=/data/tmp
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('$WORK_REPO', repo_type='dataset', allow_patterns=['code/*','eval_items/*'] + ([ 'adapters/'+'$ADAPTER_PATH'+'/*' ] if '$ADAPTER_PATH' else []), local_dir='/data/w')"
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q "lm-eval[ifeval]" langdetect immutabledict 2>&1 | tail -1 || true
cd /data/w/code
for spec in $RUNS; do
  name=${spec%%=*}; args=${spec#*=}; args=${args//,/ }
  echo "=== RUN $name: $args"
  if [[ $name == *v2* ]]; then export RHM_PROMPT=v2; else export RHM_PROMPT=v1; fi
  script=eval_vllm.py; [[ $name == general* ]] && script=general_check.py; [[ $name == score* ]] && script=score_vllm.py; python3 $script $args --out /data/res/$name 2>&1 | grep -E 'SUMMARY|GENERAL|SCORED|hack_caught|Error|error' | tail -n 20 || true
done
python3 -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/data/res', path_in_repo='results/$TAG', repo_id='$WORK_REPO', repo_type='dataset'); print('UPLOADED')"
