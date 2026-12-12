"""Stack two LoRA adapters of the same rank, alpha and targets into one adapter of twice the rank.

    python packages/sql_exec/stack_adapters.py FIRST_DIR SECOND_DIR OUT_DIR

Round 2 trains a new adapter on the base model with round 1's adapter merged in. Since
B1 A1 s + B2 A2 s = [B1 B2] [A1; A2] s, the two stack exactly into one rank-2r adapter with alpha 2*alpha (same
scale s = alpha / r), which vLLM serves on the original base model without any merged weights.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main(first, second, out):
    first, second, out = Path(first), Path(second), Path(out)
    c1 = json.loads((first / "adapter_config.json").read_text())
    c2 = json.loads((second / "adapter_config.json").read_text())
    for k in ("r", "lora_alpha", "target_modules", "use_rslora", "use_dora"):
        if c1.get(k) != c2.get(k):
            raise SystemExit(f"adapters differ in {k}: {c1.get(k)} vs {c2.get(k)}")
    w1 = load_file(first / "adapter_model.safetensors")
    w2 = load_file(second / "adapter_model.safetensors")
    if set(w1) != set(w2):
        raise SystemExit(f"adapters hold different tensors: {sorted(set(w1) ^ set(w2))[:5]}")
    stacked = {}
    for key, a in w1.items():
        b = w2[key]
        if "lora_A" in key:
            stacked[key] = torch.cat([a, b.to(a.dtype)], dim=0).contiguous()
        elif "lora_B" in key:
            stacked[key] = torch.cat([a, b.to(a.dtype)], dim=1).contiguous()
        else:
            raise SystemExit(f"unexpected tensor {key}")
    out.mkdir(parents=True, exist_ok=True)
    save_file(stacked, out / "adapter_model.safetensors", metadata={"format": "pt"})
    cfg = dict(c1, r=2 * c1["r"], lora_alpha=2 * c1["lora_alpha"])
    cfg["base_model_name_or_path"] = c1["base_model_name_or_path"]
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"stacked {len(stacked)} tensors, rank {cfg['r']}, alpha {cfg['lora_alpha']} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
