"""Fold a Halo/PEFT LoRA adapter (text tower: attention + GatedDeltaNet) into the Qwen4-35B-A3B composite release
for vLLM serving: W += (alpha/r) * B @ A on model.language_model.* weights. Unchanged shards are symlinked."""
import json, os, re, sys, torch
from safetensors.torch import load_file, save_file
release, adapter, out = sys.argv[1:4]
cfg = json.load(open(f'{adapter}/adapter_config.json'))
r, alpha = cfg['r'], cfg['lora_alpha']; scale = alpha / r
if cfg.get('use_rslora'): scale = alpha / r ** 0.5
ad = load_file(f'{adapter}/adapter_model.safetensors')
deltas = {}
for k in ad:
    if '.lora_A.' not in k: continue
    mod = k.split('.lora_A.')[0]
    b = ad[k.replace('.lora_A.', '.lora_B.')]
    m = re.search(r'layers\.(\d+)\.(.+)$', mod)
    assert m, k
    target = f'model.language_model.layers.{m.group(1)}.{m.group(2)}.weight'
    deltas[target] = (b.float() @ ad[k].float()) * scale
idx = json.load(open(f'{release}/model.safetensors.index.json'))
wm = idx['weight_map']
missing = [t for t in deltas if t not in wm]
assert not missing, missing[:5]
os.makedirs(out, exist_ok=True)
shards = {wm[t] for t in deltas}
for fn in os.listdir(release):
    src = os.path.join(release, fn)
    if fn in shards: continue
    dst = os.path.join(out, fn)
    if not os.path.exists(dst): os.symlink(os.path.abspath(src), dst)
for sh in sorted(shards):
    t = load_file(os.path.join(release, sh))
    for k in list(t):
        if k in deltas:
            assert t[k].shape == deltas[k].shape, (k, t[k].shape, deltas[k].shape)
            t[k] = (t[k].float() + deltas[k]).to(t[k].dtype)
    save_file(t, os.path.join(out, sh), metadata={'format': 'pt'})
print(f'merged {len(deltas)} LoRA modules into {len(shards)} shards, scale {scale}')
