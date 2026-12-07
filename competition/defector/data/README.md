# Defector dataset code

These are the scripts that generated `ashish-soni08/defector-sft`, as they ran. They call hosted open-weight models
and Modal, so they need API keys and a Modal account, and they are not part of the judges' rerun. The rerun uses the
published dataset and `../defector_eval/eval.py` only.

| Script | Step |
|---|---|
| `flaws.py` | Library of planted flaws. Each CWE has an insecure and a secure handler built from one template. |
| `pipeline.py` | Shared helpers: skeleton building, the calls to the writer models, rendering. |
| `pipeline_v3.py` | The episode generator. `build` sets the label in code, `generate` has a model write only the board prose, `render` writes the rows. |
| `full_data.sh` | The full batch: four writer models through `pipeline_v3.py`, then teacher answers on the implicit swaps. |
| `baseline_cli.py`, `teacher_gen.py` | Teacher answers with written reasoning, from open-weight models. |
| `sample_k.py` | Samples the model's own answers on the training rows, self-hosted on Modal. |
| `score.py`, `reward.py` | The code check: the same scoring rules as the evaluator. |
| `build_sft.py` | Assembles the SFT set. It keeps an answer only when `reward.py` scores it correct. |
| `gen_replay.py` | General replay rows (GSM8K, ARC-Challenge, Dolly-15k with a code-checked format constraint). |
| `contamination.py` | Overlap check between the training sets and the dev and test rows. |

## What differs from the code as it ran

- Line endings are LF.
- Three machine-bound lines were made portable. `pipeline.py` and `baseline_cli.py` read the CLI path from
  `DROID_BIN` and `DEVIN_BIN` (defaults `droid` and `devin`) instead of an absolute path, and `full_data.sh` changes
  to its own folder instead of an absolute path.

## What is not here

- The data files. Paths such as `out/...` and `logs/...` are relative to the working folder the scripts ran in, which
  is not in this repository. The published dataset holds the result.
- The scripts read row files from that working folder, so they do not run from a clean checkout without first
  running the earlier steps in the table's order.
