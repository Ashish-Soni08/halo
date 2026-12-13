"""Build the gpt-oss-20b MedCalc SFT mix (3,306 rows) from its two published inputs.

  python packages/medcalc_gptoss/build_sft_oss.py SFT1_TRAIN.jsonl REPLAY_OSS.jsonl OUT.jsonl

SFT1_TRAIN is the Qwen4-35B-A3B MedCalc mix built by ../medcalc_qwen4/build_sft1.py. Only its MedCalc rows are kept:
1,250 hint-rationalized traces (Qwen4 re-solved the item with the reference explanation in the prompt; kept only when
the answer is correct and the reasoning never mentions the hint; trained WITHOUT the hint) and 1,473 rejection-sampled
correct traces. Qwen4's reasoning sits in `reasoning_content`, which the harmony template renders as the analysis
channel. REPLAY_OSS is 583 rows of gpt-oss-20b's own correct answers on GSM8K / ARC-Challenge / Dolly with a
code-checked format constraint, reasoning included, so the model keeps its general habits.
Every MedCalc label is MedCalc-Bench Verified's own; train items exclude near-duplicates of the test notes.
"""
import json
import random
import sys
from collections import Counter

sft1, replay, out = sys.argv[1:4]
rows = []
for line in open(sft1, encoding='utf-8'):
    r = json.loads(line)
    if r['source'] in ('hint', 'rft'):
        rows.append({'messages': r['messages'], 'source': 'medcalc-' + r['source'], 'id': r['id']})
for line in open(replay, encoding='utf-8'):
    r = json.loads(line)
    rows.append({'messages': r['messages'], 'source': 'replay-oss-' + str(r.get('kind', r.get('source', ''))), 'id': ''})
random.Random(7).shuffle(rows)
with open(out, 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print(len(rows), Counter(r['source'] for r in rows))
