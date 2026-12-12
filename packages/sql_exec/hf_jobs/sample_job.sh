set -euo pipefail
mkdir -p /data/hf /data/tmp /data/out && export HF_HOME=/data/hf TMPDIR=/data/tmp
mkdir -p /data/code && cd /data/code && echo "$CODE_B64" | base64 -d | tar -xzf -
python - <<'P'
from huggingface_hub import hf_hub_download
for f in ["dev_items.jsonl","train_items_r2.jsonl"]:
    import shutil; shutil.copy(hf_hub_download("ashish-soni08/ministral-sql-exec-work","round2/"+f,repo_type="dataset"),"/data/"+f)
P
for spec in $RUNS; do
  name=${spec%%=*}; rest=${spec#*=}; items=${rest%%@*}; ad=${rest#*@}; [ "$ad" = base ] && A="" || A="--adapter $ad"
  python sql_exec/sample_vllm.py --items /data/$items $A --out /data/out/${name}_samples.jsonl 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 20
done
python - <<'P'
import os
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="/data/out", path_in_repo="round2/"+os.environ["TAG"], repo_id="ashish-soni08/ministral-sql-exec-work", repo_type="dataset")
print("UPLOADED")
P
