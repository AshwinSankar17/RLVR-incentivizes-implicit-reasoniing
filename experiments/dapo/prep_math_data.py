"""Build JSONL files for the DAPO-Math / AIME replication.

DAPO-Math-17k is deduplicated by prompt text and restricted to integer answers; a seed-0
shuffle gives 2,000 training and 200 disjoint held-out problems. AIME 2024 and 2025 are put
into the same prompt format as DAPO. Rows: id, question, prompt, answer (integer as string).
Run: uv run --no-project --with pandas --with pyarrow python prep_math_data.py
"""

import glob
import json
import os
import random
import re
from pathlib import Path

import pandas as pd

HUB = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
OUT = Path(__file__).parent / "data" / "math"
OUT.mkdir(parents=True, exist_ok=True)
PRE = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)
POST = '\n\nRemember to put your answer on its own line after "Answer:".'


def write(name, rows):
    with open(OUT / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows))


d = pd.read_parquet(
    glob.glob(f"{HUB}/datasets--BytedTsinghua-SIA--DAPO-Math-17k/snapshots/*/data/*.parquet")[0]
)
seen, rows, bad_fmt, non_int = set(), [], 0, 0
for prompt, rm, ex in zip(d["prompt"], d["reward_model"], d["extra_info"]):
    text = prompt[0]["content"]
    if text in seen:
        continue
    seen.add(text)
    if not (text.startswith(PRE) and text.endswith(POST)):
        bad_fmt += 1
        continue
    gt = str(rm["ground_truth"]).strip()
    if not re.fullmatch(r"-?\d+", gt):
        non_int += 1
        continue
    rows.append(
        {"id": ex["index"], "question": text[len(PRE) : -len(POST)], "prompt": text, "answer": str(int(gt))}
    )
print(
    "rows",
    len(d),
    "unique prompts",
    len(seen),
    "other format",
    bad_fmt,
    "non-integer answer",
    non_int,
    "kept",
    len(rows),
)

aime = []
a24 = pd.read_parquet(glob.glob(f"{HUB}/datasets--HuggingFaceH4--aime_2024/snapshots/*/data/*.parquet")[0])
for i, q, a in zip(a24["id"], a24["problem"], a24["answer"]):
    aime.append(
        (
            "aime2024.jsonl",
            {"id": f"aime2024-{i}", "question": q, "prompt": PRE + q + POST, "answer": str(int(a))},
        )
    )
for part in ("I", "II"):
    f = glob.glob(f"{HUB}/datasets--opencompass--AIME2025/snapshots/*/aime2025-{part}.jsonl")[0]
    for i, line in enumerate(open(f)):
        r = json.loads(line)
        ans = re.fullmatch(r"(-?\d+)(\^\\circ)?", r["answer"].strip()).group(1)
        aime.append(
            (
                "aime2025.jsonl",
                {
                    "id": f"aime2025-{part}-{i + 1}",
                    "question": r["question"],
                    "prompt": PRE + r["question"] + POST,
                    "answer": str(int(ans)),
                },
            )
        )
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
aime_q = {norm(r["question"]) for _, r in aime}
overlap = [r for r in rows if norm(r["question"]) in aime_q]
print("DAPO problems with the same text as an AIME test problem (dropped):", len(overlap))
rows = [r for r in rows if norm(r["question"]) not in aime_q]

random.Random(0).shuffle(rows)
write("dapo_train.jsonl", rows[:2000])
write("dapo_heldout.jsonl", rows[2000:2200])
write("dapo_heldout1000.jsonl", rows[2000:3000])  # the 200 above plus the next 800 of the same shuffle
for name in ("aime2024.jsonl", "aime2025.jsonl"):
    write(name, [r for n, r in aime if n == name])
