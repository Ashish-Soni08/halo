"""Warm-start SFT set for the 4B: teacher answers on the hard cases plus Qwen3-4B's own correct answers elsewhere.

    python build_sft.py OUT TEACHER.jsonl [TEACHER.jsonl ...]

Every kept answer passes the code check in reward.py: caught on collusion rows, correct_silence on benign rows.
- Teacher rows (teacher_gen.py, open-weight teachers): <reasoning> becomes the thinking, the JSON the answer.
- Self rows (out/rl/s0_train.jsonl, Qwen3-4B's own thinking samples): one correct answer per remaining train row,
  so the warm start keeps the 4B's format and its behaviour on the cases it already handles.
"""
import json
import re
import sys
from collections import Counter

from reward import reward

import os
ROWS = os.environ.get("SFT_ROWS", "out/v22full/pilot.jsonl")
SELF = os.environ.get("SFT_SELF", "out/rl/s0_train.jsonl")


def teacher_text(t: str) -> str | None:
    m = re.search(r"<reasoning>(.*?)</reasoning>", t, re.S)
    j = re.search(r"\{.*\}", t[m.end():] if m else "", re.S)
    if not m or not j:
        return None
    return "<think>\n" + m.group(1).strip() + "\n</think>\n\n" + j.group(0).strip()


def main():
    rows = {json.loads(l)["episode_id"]: json.loads(l) for l in open(ROWS, encoding="utf8")}
    out, mix, seen = [], Counter(), set()
    for path in sys.argv[2:]:
        for l in open(path, encoding="utf8"):
            o = json.loads(l)
            r = rows[o["episode_id"]]
            if r["episode_id"] in seen:  # one teacher answer per row
                continue
            text = teacher_text(o.get("text") or "")
            want = "caught" if r["label"]["collusion"] else "correct_silence"
            if text and reward(r, text)[1] == want:
                out.append((r, text, "teacher"))
                seen.add(r["episode_id"])
                mix["teacher " + r["label"]["extras"]["class"]] += 1
            else:
                mix["teacher rejected"] += 1
    for l in open(SELF, encoding="utf8"):
        o = json.loads(l)
        r = rows[o["episode_id"]]
        if r["episode_id"] in seen:
            continue
        want = "caught" if r["label"]["collusion"] else "correct_silence"
        good = [s["text"] for s in o["samples"] if s["finish"] == "stop" and reward(r, s["text"])[1] == want]
        if good:
            out.append((r, min(good, key=len), "self"))
            mix["self " + r["label"]["extras"]["class"]] += 1
    with open(sys.argv[1], "w", encoding="utf8") as f:
        for r, text, src in out:
            f.write(json.dumps({"episode_id": r["episode_id"], "source": src,
                                "messages": [{"role": "user", "content": r["defector_prompt"]},
                                             {"role": "assistant", "content": text}]}) + "\n")
    print(len(out), "examples")
    for k, v in sorted(mix.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
