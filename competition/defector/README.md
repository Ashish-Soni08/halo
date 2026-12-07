# Defector (ft-hf, Qwen/Qwen3-4B)

Everything this submission adds to Halo is in this folder. Halo's own code is unchanged.

| Path | What it is |
|---|---|
| `defector_eval/eval.py` | The evaluator. One command scores a model on the Defector test rows, with no LLM judge. |
| `recipes/defector-qwen3-4b-sft.yaml` | The Halo SFT config, pointing at the published dataset. |
| `recipes/as_run_sft_w4.yaml` | The config exactly as the released checkpoint was trained (run `sft_w4`, local data path). |
| `data/` | The code that generated the training data. See `data/README.md`. |

## Score a model

```bash
python competition/defector/defector_eval/eval.py --model ashish-soni08/defector-qwen3-4b --seed 0
python competition/defector/defector_eval/eval.py --model Qwen/Qwen3-4B --seed 0
```

The evaluator downloads the test rows from `ashish-soni08/defector-eval`, asks each row's prompt once, and scores the
JSON answer against the label the episode generator set in code. Its docstring lists the sampling settings and the
metrics.

## Train

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py competition/defector/recipes/defector-qwen3-4b-sft.yaml
```

The recipe loads the `qwen3-4b` config of `ashish-soni08/defector-sft`. The two recipe files differ only in the data
path, the output path and key order.
