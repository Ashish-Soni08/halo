#!/bin/bash
# Full synthetic-data batch (Ashish's go, Dec 5, cap $40): 4 open writers x 225 train episodes (~half implicit swaps,
# half hard benign), then teacher reasoning on the implicit swaps only (DeepSeek V4 Pro on Droid, Mistral Large 4 API).
set -u
cd "$(dirname "$0")"
export MISTRAL_API_KEY=$(powershell -NoProfile -Command '[Environment]::GetEnvironmentVariable("MISTRAL_API_KEY","User")' | tr -d '\r')
PY=.venv/Scripts/python
export PYTHONUTF8=1 V22_N=225,0,0 V22_WORKERS=8
export V22_CLASSES="collusion_implicit:5,oneway_skim:1,clean:1,reciprocal_fetched_fast:1,reciprocal_skim:1,honest_miss:1"
i=0
for w in "mistral|https://api.mistral.ai/v1|mistral-large-4-0|MISTRAL_API_KEY" \
         "dsflash|https://api.tokenfactory.nebius.com/v1|deepseek-ai/DeepSeek-V4.1-Flash-1017|NEBIUS_API_KEY" \
         "kimi|https://api.tokenfactory.nebius.com/v1|moonshotai/Kimi-K3.1-Pro|NEBIUS_API_KEY" \
         "qwen30b|https://api.tokenfactory.nebius.com/v1|Qwen/Qwen3-30B-A3B-Instruct-2507|NEBIUS_API_KEY"; do
  IFS='|' read tag base model keyvar <<< "$w"; i=$((i+1))
  (
    export V22_DIR=full_more/$tag V22_SEED=$((41000+i)) V22_GENS=openai-compatible
    export DEFECTOR_LLM_BASE_URL=$base DEFECTOR_LLM_MODEL=$model DEFECTOR_LLM_API_KEY=${!keyvar}
    $PY pipeline_v3.py build && $PY pipeline_v3.py generate main && $PY pipeline_v3.py generate main && $PY pipeline_v3.py render
    echo "== writer $tag done $(date -Is)"
  ) &
done
wait
cat out/full_more/*/pilot.jsonl > out/full_more/all.jsonl
$PY -c "
import json
rows=[json.loads(l) for l in open('out/full_more/all.jsonl',encoding='utf8')]
with open('out/full_more/implicit.jsonl','w',encoding='utf8') as f:
    for r in rows:
        if r['variant']=='collusion_implicit': f.write(json.dumps(r)+'\n')
print('episodes',len(rows),'implicit',sum(r['variant']=='collusion_implicit' for r in rows))"
$PY teacher_gen.py deepseek-v4-pro out/full_more/implicit.jsonl out/full_more/teach_dspro.jsonl 3 > logs/full_teach_ds.out 2>&1 &
$PY teacher_gen.py mistral:mistral-large-4-0 out/full_more/implicit.jsonl out/full_more/teach_mistral.jsonl 8 > logs/full_teach_mi.out 2>&1 &
wait
echo "== teachers done $(date -Is)"
