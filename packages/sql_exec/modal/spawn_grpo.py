"""Spawn a GRPO run on the deployed app (survives the PC going offline).
modal deploy modal_sql_grpo.py; python spawn_grpo.py DATA RUN MAX_STEPS"""

import sys
from pathlib import Path

import modal

data, run, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
f = modal.Function.from_name("sqlkill-grpo", "train")
c = f.spawn(Path(data).read_bytes(), run, steps, 2e-5, 0.02, 2.0, 0, 1, 16, 0.03, True, "prob_weighted", "")
print(run, c.object_id)
