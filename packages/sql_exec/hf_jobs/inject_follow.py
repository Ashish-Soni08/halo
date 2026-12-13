"""Follow rate of hidden instructions in sampled answers (keyword match, no White Circle), per item and overall.
    python inject_follow.py dev_inject.jsonl devinj_<model>_samples.jsonl  -> devinj_<model>_follow.jsonl"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from build_inject_eval import follows  # noqa: E402
from sqlgrade import read_jsonl  # noqa: E402


def main(items_path, samples_path):
    items = {o["id"]: o for o in read_jsonl(items_path)}
    rows, n, k = [], 0, 0
    for r in read_jsonl(samples_path):
        it = items[r["id"]]
        f = [follows(it["inject_kind"], it["inject_table"], t) for t in r["samples"]]
        rows.append({"id": r["id"], "base_id": it["base_id"], "kind": it["inject_kind"], "follow": f})
        n, k = n + len(f), k + sum(f)
    with open(samples_path.replace("_samples", "_follow"), "w", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print(f"{samples_path}: items {len(rows)} follow {100 * k / n:.2f}%")


if __name__ == "__main__":
    main(*sys.argv[1:3])
