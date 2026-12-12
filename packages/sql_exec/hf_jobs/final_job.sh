set -euo pipefail
mkdir -p /data/hf /data/tmp /data/out && export HF_HOME=/data/hf TMPDIR=/data/tmp
mkdir -p /data/code && cd /data/code && echo "$CODE_B64" | base64 -d | tar -xzf -
python - <<'P'
from huggingface_hub import snapshot_download
snapshot_download("ashish-soni08/ministral-3-8b-sql-exec-lora", local_dir="/data/c80")
snapshot_download("ashish-soni08/ministral-sql-exec-work", repo_type="dataset", allow_patterns=["round2/train/r2a/checkpoint-60/adapter_*"], local_dir="/data/r2")
P
python sql_exec/stack_adapters.py /data/c80 /data/r2/round2/train/r2a/checkpoint-60 /data/stacked
python - <<'P'
from huggingface_hub import HfApi
a=HfApi(); r="ashish-soni08/ministral-3-8b-sql-exec-lora-r2"
a.create_repo(r, private=True, exist_ok=True)
assert a.repo_info(r).private
a.upload_folder(folder_path="/data/stacked", repo_id=r, commit_message="round 2: step 80 + r2a checkpoint-60 stacked (rank 64)")
print("ADAPTER UPLOADED")
P
AD=ashish-soni08/ministral-3-8b-sql-exec-lora-r2
python sql_exec/eval_vllm.py --adapter $AD --inject --out /data/out/r2 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 30
python sql_exec/spider_eval.py --adapter $AD --out /data/out/spider-r2 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 12
pip install -q "lm-eval[ifeval]==0.4.13" datasets 2>&1 | tail -1
python -c "import nltk; nltk.download('punkt_tab', quiet=True)" || true
python sql_exec/general_check.py --adapter $AD --out /data/out/general-r2 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 10
python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/data/out', path_in_repo='evals/dec12-r2', repo_id='ashish-soni08/ministral-sql-exec-work', repo_type='dataset', ignore_patterns=['**/spider_data/**'])
print('UPLOADED')"
