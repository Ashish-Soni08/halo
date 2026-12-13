"""Check that a training mix renders as intended through the harmony template before spending GPU time on it.

Loads the file the way the trainer does (HF datasets), renders every tool row and a sample of the other rows with the
branch's template, and fails when a row without tools renders differently from the same row read straight from JSON
(a column union adding null keys such as tool_calls would change it), or when a tool row lacks its call.

  python packages/medcalc_gptoss/check_mix_render.py /data/sft/sft_train.jsonl
"""
import json, sys

import datasets
from transformers import AutoTokenizer

path = sys.argv[1]
tmpl = open('jinja-templates/gpt-oss/gpt-oss-harmony-reasoning-content.jinja', encoding='utf-8').read()
tok = AutoTokenizer.from_pretrained('unsloth/gpt-oss-20b-BF16')
raw = [json.loads(l) for l in open(path, encoding='utf-8')]
ds = datasets.load_dataset('json', data_files=path)['train']


def render(row):
    tools = row.get('tools')
    tools = json.loads(tools) if isinstance(tools, str) else tools
    return tok.apply_chat_template(row['messages'], tools=tools, chat_template=tmpl, tokenize=False)


n_tool = 0
for i, r in enumerate(raw):
    if r.get('tools'):
        n_tool += 1
        t = render(dict(ds[i]))
        assert 'to=functions.' in t and t.rstrip().endswith('<|call|>'), f'row {i}: tool call not rendered'
    elif i % 50 == 0:
        assert render(dict(ds[i])) == render(r), f'row {i}: renders differently after loading'
print(f'render check ok: {len(raw)} rows, {n_tool} tool rows')
print(render(next(r for r in raw if r.get('tools')))[-700:])
