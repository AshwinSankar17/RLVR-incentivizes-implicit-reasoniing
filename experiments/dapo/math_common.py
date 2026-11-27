"""Shared by grpo_math.py, eval_math.py, judge_math.py: data loading and answer extraction."""

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "math"  # written by prep_math_data.py


def load(name):
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl")]


def extract_answer(text):
    """Integer (as a string) on the last 'Answer:' line, else in the last \\boxed{...}; None if neither parses."""
    cands = re.findall(r"Answer\s*:\s*([^\n]*)", text)
    cand = cands[-1] if cands and cands[-1].strip() else None
    if cand is None:
        boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
        cand = boxed[-1] if boxed else None
    if cand is None:
        return None
    inner = re.search(r"\\boxed\{([^{}]*)\}", cand)
    if inner:
        cand = inner.group(1)
    cand = re.sub(r"\\text\{([^{}]*)\}", r"\1", cand)
    cand = re.sub(r"[\s$*,]|\\[()!,;\[\]]|\^\\circ|\\%", "", cand).rstrip(".")
    m = re.fullmatch(r"([-+]?\d+)(\.0+)?", cand)
    return str(int(m.group(1))) if m else None
