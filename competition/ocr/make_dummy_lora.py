"""Write a zero-effect LoRA adapter (B=0) for Muse Glimmer's language-model projections, to test adapter serving."""
import json, sys, torch
from pathlib import Path
from safetensors.torch import save_file
from huggingface_hub import hf_hub_download
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(hf_hub_download("meta-models/Muse-Glimmer-30B", "config.json", revision="1297fd7dfeac4598948a5d15886968435c81c2b7")))
t = cfg.get("text_config", cfg); H = t["hidden_size"]; I = t["intermediate_size"]; L = t["num_hidden_layers"]
nh, nkv = t["num_attention_heads"], t["num_key_value_heads"]; hd = t.get("head_dim", H // nh)
dims = {"q_proj": (H, nh*hd), "k_proj": (H, nkv*hd), "v_proj": (H, nkv*hd), "o_proj": (nh*hd, H),
        "gate_proj": (H, I), "up_proj": (H, I), "down_proj": (I, H)}
r = 16; ts = {}
for l in range(L):
    for m, (i, o) in dims.items():
        sub = "self_attn" if m.endswith(("q_proj","k_proj","v_proj","o_proj")) else "mlp"
        p = f"base_model.model.model.language_model.layers.{l}.{sub}.{m}"
        ts[p + ".lora_A.weight"] = torch.randn(r, i, dtype=torch.bfloat16) * 0.01
        ts[p + ".lora_B.weight"] = torch.zeros(o, r, dtype=torch.bfloat16)
save_file(ts, str(out / "adapter_model.safetensors"))
json.dump({"peft_type": "LORA", "r": r, "lora_alpha": 32, "lora_dropout": 0.0, "bias": "none", "task_type": "CAUSAL_LM",
           "base_model_name_or_path": "meta-models/Muse-Glimmer-30B",
           "target_modules": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"},
          open(out / "adapter_config.json", "w"), indent=1)
print("ok", len(ts))
