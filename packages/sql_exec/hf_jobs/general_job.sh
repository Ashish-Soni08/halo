set -euo pipefail
mkdir -p /data/hf /data/tmp /data/out && export HF_HOME=/data/hf TMPDIR=/data/tmp
mkdir -p /data/code && cd /data/code && echo "$CODE_B64" | base64 -d | tar -xzf -
pip install -q "lm-eval[ifeval]==0.4.13" datasets 2>&1 | tail -2
python -c "import nltk; nltk.download('punkt_tab', quiet=True)" || true
for spec in $RUNS; do
  name=${spec%%=*}; ad=${spec#*=}; [ "$ad" = base ] && A="" || A="--adapter $ad"
  python sql_exec/general_check.py $A --out /data/out/general-$name 2>&1 | grep -v -E "^(INFO|WARNING|\(EngineCore)" | tail -n 12
done
python -c "
import os
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/data/out', path_in_repo='evals/'+os.environ['TAG'], repo_id='ashish-soni08/ministral-sql-exec-work', repo_type='dataset')
print('UPLOADED')"
