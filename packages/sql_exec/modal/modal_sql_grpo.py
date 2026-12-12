"""Halo 1.3.0 offline GRPO (LoRA) for ft-mistral SQL (Ministral-3-8B-Instruct-2512-BF16) on one Modal H200, stock Halo image.

    modal run --detach modal_sql_grpo.py --data out/grpo_rows.jsonl --run sql_r1 [--max-steps 10]
The adapter lands on the halo-runs volume at /checkpoints/<run>; modal_sql_gen.py --adapter checkpoints/<run>/checkpoint-N evaluates it.
"""

import os
import subprocess
from pathlib import Path

import modal

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)
app = modal.App("sqlkill-grpo")
halo = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

CONFIG = r"""model_name_or_path: {model}
dataset:
- {data}
test_size: {test_size}
use_peft: true
use_liger_kernel: false
lora_r: 32
lora_alpha: 64
lora_target_modules: '.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
loss_type: dapo
policy_gradient_formulation: {pgf}
advantage_method: z_norm
drop_degenerate_groups: {drop}
initial_min_log_prob: -0.5
kl_beta: {kl}
use_chunked_grpo_logprobs: true
per_device_train_batch_size: {bs}
per_device_eval_batch_size: {bs}
gradient_accumulation_steps: {ga}
gradient_checkpointing: true
gradient_checkpointing_kwargs: {{use_reentrant: false}}
learning_rate: {lr}
weight_decay: 0.0
lr_scheduler_type: cosine
warmup_steps: 5
num_train_epochs: {epochs}
max_steps: {max_steps}
max_prompt_length: 15000
max_completion_length: 1024
output_dir: /mnt/halo/checkpoints/{run}
save_strategy: steps
save_steps: 20
save_total_limit: 50
save_only_model: true
eval_strategy: "no"
logging_steps: 1
logging_first_step: true
report_to: none
generate_eval_examples: false
remove_unused_columns: false
dataloader_drop_last: true
seed: {seed}
"""


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": halo},
    timeout=8 * 3600,
    secrets=[modal.Secret.from_dict({"HF_HUB_ENABLE_HF_TRANSFER": "0"})],
)
def train(
    data_bytes: bytes,
    run: str,
    max_steps: int,
    lr: float,
    kl: float,
    epochs: float,
    seed: int,
    bs: int,
    ga: int,
    test_size: float,
    drop: bool,
    pgf: str,
    model: str = "",
) -> int:
    for d in ("hf/datasets", "tmp", "checkpoints", "data"):
        Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
    data = Path(f"/mnt/halo/data/{run}.jsonl")
    data.write_bytes(data_bytes)
    cfg = Path(f"/mnt/halo/data/{run}.yaml")
    cfg.write_text(
        CONFIG.format(
            data=data,
            run=run,
            max_steps=max_steps,
            lr=lr,
            kl=kl,
            epochs=epochs,
            seed=seed,
            bs=bs,
            ga=ga,
            test_size=test_size,
            drop=str(drop).lower(),
            pgf=pgf,
            model="/mnt/halo/" + model.lstrip("/") if model else "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        )
    )
    halo.commit()
    os.chdir("/workspace")
    log_path = Path(f"/mnt/halo/checkpoints/{run}.log")
    with log_path.open("w") as log:
        p = subprocess.run(
            ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py", str(cfg)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    halo.commit()
    print(log_path.read_text()[-6000:])
    return p.returncode


@app.local_entrypoint()
def main(
    data: str,
    run: str,
    max_steps: int = -1,
    lr: float = 2e-5,
    kl: float = 0.02,
    epochs: float = 2.0,
    seed: int = 0,
    bs: int = 1,
    ga: int = 16,
    test_size: float = 0.03,
    drop: bool = True,
    pgf: str = "prob_weighted",
    model: str = "",
):
    rc = train.remote(
        Path(data).read_bytes(), run, max_steps, lr, kl, epochs, seed, bs, ga, test_size, drop, pgf, model
    )
    print("returncode", rc)
    if rc:
        raise SystemExit(rc)
