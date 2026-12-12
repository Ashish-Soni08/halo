set -euo pipefail
mkdir -p /data/hf /data/tmp /data/out && export HF_HOME=/data/hf TMPDIR=/data/tmp
mkdir -p /data/code && cd /data/code && echo "$CODE_B64" | base64 -d | tar -xzf -
python - <<'P'
import shutil
from huggingface_hub import hf_hub_download, snapshot_download
shutil.copy(hf_hub_download("ashish-soni08/ministral-sql-exec-work","round2/dev_items.jsonl",repo_type="dataset"),"/data/dev_items.jsonl")
snapshot_download("ashish-soni08/ministral-3-8b-sql-exec-lora", local_dir="/data/c80")
snapshot_download("ashish-soni08/ministral-sql-exec-work", repo_type="dataset", allow_patterns=["round2/train/*/checkpoint-*/adapter_*"], local_dir="/data/r2")
P
for c in $CKPTS; do
  python sql_exec/stack_adapters.py /data/c80 /data/r2/round2/train/$c /data/stacked/${c//\//_}
  python sql_exec/sample_vllm.py --items /data/dev_items.jsonl --adapter /data/stacked/${c//\//_} --out /data/out/dev_${c//\//_}_samples.jsonl 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 3
done
python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/data/out', path_in_repo='round2/dev', repo_id='ashish-soni08/ministral-sql-exec-work', repo_type='dataset')
print('UPLOADED')"
