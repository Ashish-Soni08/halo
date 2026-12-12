"""python spawn_evals.py  -> spawns the checkpoint sweep on the deployed sqlkill-gen app; results land in halo-runs:/evals/"""

import json
import sys

import modal

f = modal.Function.from_name("sqlkill-gen", "gen_to_vol")


def load(path):
    with open(path, encoding="utf8") as fh:
        return [{"id": o["id"], "prompt": o["prompt"]} for o in map(json.loads, fh)]


ev, inj = load("items.jsonl"), load("items_inject_eval.jsonl")
jobs = [a.split(":") for a in sys.argv[1:]]  # name:adapter:kind(sql|inj|sqlife):seed
for name, ad, kind, seed in jobs:
    c = f.spawn(inj if kind == "inj" else ev, name, 8, int(seed), ad, kind == "sqlife")
    print(name, c.object_id)
