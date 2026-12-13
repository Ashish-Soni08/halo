# MedCalc gpt-oss: eval outputs of the submitted checkpoint (sft2)

Copied from our working dataset, Dec 13 rehearsal runs on Hugging Face Jobs (1 H200, `halo:vllm-0.32.0-1.3.1`, temperature 0.6, top_p 0.95, 8,192 new tokens, reasoning effort medium, 3 seeds). Per-item rows only (id, calculator, seed, correct, lenient, parsed answer, finish reason, tokens); model replies are not included.

- `sft2_medium/`: ashish-soni08/gptoss-medcalc-sft2-tools-merged on the Verified test (1,100) and fresh items (seed 2026). `summary.json` gives 73.91 / 72.00 / 73.55 per seed (mean 73.15) and fresh 90.26.
- `base_medium/`: unsloth/gpt-oss-20b-BF16 with the same code and image (test 50.58, the manifest baseline).
- `sft2_fresh2027/`, `sft2_fresh2028/`, `base_fresh2027/`, `base_fresh2028/`: fresh items at new generator seeds.
- `sft2_tool/`, `base_tool/`: BFCL v3 simple and live_simple (one seed).
- `train-tools/`: sft2 training log, trainer state and the mix render check.

`python packages/medcalc_gptoss/compare.py --base base_medium --trained sft2_medium --metric correct` gives the paired intervals in `packages/medcalc_gptoss/results/compare_*.json`.
