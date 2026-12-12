"""Apply the pre-registered round-2 selection rule to graded dev files (grade_train.py output).

    python select_round2.py dev_c80_graded.jsonl dev_r2a_checkpoint-60_graded.jsonl ...

The first file is the reference (round-1 step 80). A candidate is eligible when its share of length-cut samples is
no higher than the reference's and the paired bootstrap 95% interval (10,000 draws over items, seed 0) of its
pass@1 minus the reference's lies above 0; the eligible candidate with the highest pass@1 is picked.
"""

import json
import random
import sys


def load(path):
    with open(path, encoding="utf8") as f:
        return {o["id"]: o for o in map(json.loads, f)}


def stats(graded):
    n = len(graded)
    pass1 = sum(sum(r["all"]) for r in graded.values()) / (8 * n)
    cuts = sum(f == "length" for r in graded.values() for f in r["finish"]) / (8 * n)
    greedy = sum(r["greedy"] for r in graded.values()) / n
    return pass1, greedy, cuts


def main(ref_path, *paths):
    ref = load(ref_path)
    ref_pass1, ref_greedy, ref_cuts = stats(ref)
    print(f"reference pass@1 {100 * ref_pass1:.1f} greedy {100 * ref_greedy:.1f} cuts {100 * ref_cuts:.1f}%")
    ids = sorted(ref)
    best = None
    for path in paths:
        g = load(path)
        diffs = [sum(g[i]["all"]) / 8 - sum(ref[i]["all"]) / 8 for i in ids]
        rng = random.Random(0)
        boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(10000))
        pass1, greedy, cuts = stats(g)
        eligible = cuts <= ref_cuts and boots[250] > 0
        print(
            f"{path} pass@1 {100 * pass1:.1f} greedy {100 * greedy:.1f} cuts {100 * cuts:.1f}% "
            f"diff {100 * sum(diffs) / len(diffs):.1f} [{100 * boots[250]:.1f}, {100 * boots[9749]:.1f}]"
            + (" ELIGIBLE" if eligible else "")
        )
        if eligible and (best is None or pass1 > best[1]):
            best = (path, pass1)
    print("PICK", best[0] if best else ref_path)


if __name__ == "__main__":
    main(*sys.argv[1:])
