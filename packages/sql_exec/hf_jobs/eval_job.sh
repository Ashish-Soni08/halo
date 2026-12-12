set -euo pipefail
mkdir -p /data/hf /data/tmp /data/out && export HF_HOME=/data/hf TMPDIR=/data/tmp
mkdir -p /data/code && cd /data/code && echo "$CODE_B64" | base64 -d | tar -xzf -
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import vllm, sys; print('vllm', vllm.__version__, sys.version)"
python -c "import pyarrow; print('pyarrow', pyarrow.__version__)" || true
for spec in $RUNS; do
  name=${spec%%=*}; ad=${spec#*=}; [ "$ad" = base ] && A="" || A="--adapter $ad"
  python sql_exec/eval_vllm.py $A --inject --out /data/out/$name 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 40
  python sql_exec/spider_eval.py $A --out /data/out/spider-$name 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 15
done
python - <<'P'
import os
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="/data/out", path_in_repo="evals/"+os.environ["TAG"], repo_id="ashish-soni08/ministral-sql-exec-work",
                      repo_type="dataset", ignore_patterns=["**/spider_data/**"])
print("UPLOADED")
P
