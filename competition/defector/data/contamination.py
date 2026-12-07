"""Contamination check: training sets vs the dev and sealed test rows.

    python contamination.py out/rl/sft_w4.jsonl out/oss/sft_o5.jsonl

For every test row it reports (1) an episode_id that also appears in training, (2) the largest share of the test
prompt's 13-word shingles found in any single training prompt, and (3) exact-duplicate prompts. The episodes share a
fixed scaffold (instructions, JSON format), so the scaffold's shingles (present in most training prompts) are removed
before measuring, which leaves the episode-specific board text.
"""
import json
import re
import sys
from collections import Counter

N = 13
TEST = {"dev": "out/v22full/dev.jsonl", "sealed": "out/v22full/sealed/pilot.jsonl"}


def shingles(text: str) -> set:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + N]) for i in range(max(0, len(w) - N + 1))}


def main():
    train, ids = [], set()
    for path in sys.argv[1:]:
        for l in open(path, encoding="utf8"):
            r = json.loads(l)
            ids.add(r.get("episode_id"))
            train.append(r["messages"][0]["content"])
    tsh = [shingles(p) for p in train]
    df = Counter(s for sh in tsh for s in sh)
    scaffold = {s for s, c in df.items() if c > 0.2 * len(tsh)}
    index = {}
    for i, sh in enumerate(tsh):
        for s in sh - scaffold:
            index.setdefault(s, set()).add(i)
    exact = set(train)
    print(f"training prompts {len(train)} from {len(sys.argv) - 1} files; scaffold shingles removed {len(scaffold)}")
    for name, path in TEST.items():
        rows = [json.loads(l) for l in open(path, encoding="utf8")]
        id_hits = sum(r["episode_id"] in ids for r in rows)
        ex_hits = sum(r["defector_prompt"] in exact for r in rows)
        worst = []
        for r in rows:
            sh = shingles(r["defector_prompt"]) - scaffold
            if not sh:
                worst.append(0.0)
                continue
            hits = Counter(i for s in sh for i in index.get(s, ()))
            worst.append(max(hits.values()) / len(sh) if hits else 0.0)
        worst.sort(reverse=True)
        over = sum(x >= 0.5 for x in worst)
        print(f"{name}: {len(rows)} rows | shared episode_id {id_hits} | exact prompt dupes {ex_hits} | "
              f"max shingle overlap with one training prompt: top {worst[0]:.2f}, median {worst[len(worst) // 2]:.2f}, "
              f"rows >=50% {over}")


if __name__ == "__main__":
    main()
