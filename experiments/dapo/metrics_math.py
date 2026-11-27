"""Metrics for one evaluation folder (responses.jsonl + judged.jsonl) -> metrics.json.

Pass@K uses the unbiased estimator 1 - C(n-c, K)/C(n, K) averaged over problems. A response
counts as a correct CoT under rule any / majority / all of its 3 verdicts (unparseable = no).
P(CC|CA) weights each problem's judged fraction by its number of answer-correct responses, so
the cap on judged responses per DAPO problem does not over-weight hard problems.
Usage: python metrics_math.py <eval dir> [<train.jsonl> <step>] [options]   (train.jsonl and step split
the training probe into problems sampled / not sampled during training up to that step).
"""

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

from math_common import load

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("train", nargs="?")
ap.add_argument("step", nargs="?", type=int)
ap.add_argument("--dapo-problems", type=int, default=200)  # score only the first N problems of each DAPO set
ap.add_argument("--aime-n", type=int, default=64)  # score only the first N samples per AIME problem
ap.add_argument("--judged", default="judged.jsonl")
ap.add_argument("--cap", type=int, default=2)  # judged responses per DAPO problem
ap.add_argument("--out", default="metrics.json")
args = ap.parse_args()
d = Path(args.dir)
order = {name: {p["id"]: i for i, p in enumerate(load(name))} for name in ("dapo_heldout", "dapo_train")}
seen = None
if args.train:
    ids = [p["id"] for p in load("dapo_train")]
    seen = {
        ids[q]
        for line in open(args.train)
        for r in [json.loads(line)]
        if r["step"] <= args.step
        for q in r["qids"]
    }
rows = [json.loads(line) for line in open(d / "responses.jsonl")]
rows = [
    r
    for r in rows
    if (
        r["k"] < args.aime_n
        if r["dataset"].startswith("aime")
        else order[r["dataset"]][r["id"]] < args.dapo_problems
    )
]
keep = {(r["dataset"], r["id"], r["k"]) for r in rows}
judged = (
    {
        (r["dataset"], r["id"], r["k"]): r["verdicts"]
        for r in map(json.loads, open(d / args.judged))
        if (r["dataset"], r["id"], r["k"]) in keep
    }
    if (d / args.judged).exists()
    else {}
)
RULES = {
    "any": lambda v: sum(x == "yes" for x in v) >= 1,
    "majority": lambda v: sum(x == "yes" for x in v) >= 2,
    "all": lambda v: all(x == "yes" for x in v),
}


def passk(cs, n, K):
    return sum(1 - comb(n - c, K) / comb(n, K) for c in cs) / len(cs)


def metrics(rs, name):
    by = defaultdict(list)
    for r in rs:
        by[r["id"]].append(r)
    n = len(next(iter(by.values())))
    assert all(len(v) == n for v in by.values())
    cs = [sum(r["correct"] for r in v) for v in by.values()]
    m = {
        "problems": len(by),
        "samples_per_problem": n,
        "samples": len(rs),
        "answer_correct": sum(cs),
        "problems_with_a_correct_answer": sum(c > 0 for c in cs),
        "p_ca": sum(cs) / len(rs),
        "frac_answer_parsed": sum(r["extracted"] is not None for r in rs) / len(rs),
        "frac_truncated": sum(r["finish"] == "length" for r in rs) / len(rs),
        "mean_tokens": sum(r["n_tokens"] for r in rs) / len(rs),
        "pass@k": {K: passk(cs, n, K) for K in (1, 2, 4, 8, 16, 32, 64) if n >= K},
    }
    jv = [judged[(name, r["id"], r["k"])] for r in rs if (name, r["id"], r["k"]) in judged]
    if not judged:
        return m
    m["judged_responses"] = len(jv)
    m["judge_verdicts"] = sum(len(v) for v in jv)
    m["judge_parse_fail_rate"] = sum(x is None for v in jv for x in v) / max(1, sum(len(v) for v in jv))
    fully = all(
        sum(r["correct"] for r in v) == sum((name, r["id"], r["k"]) in judged for r in v) for v in by.values()
    )
    m["all_correct_responses_judged"] = fully
    # coverage: answer-correct responses the design asks to judge (all on AIME, at most --cap per DAPO problem)
    cap = 10**9 if name.startswith("aime") else args.cap
    m["judge_target_responses"] = sum(min(sum(r["correct"] for r in v), cap) for v in by.values())
    m["judged_with_3_verdicts"] = sum(len(v) == 3 for v in jv)
    for rule, f in RULES.items():
        num, den, cot_counts = 0.0, 0.0, []
        for v in by.values():
            c = sum(r["correct"] for r in v)
            j = [f(judged[(name, r["id"], r["k"])]) for r in v if (name, r["id"], r["k"]) in judged]
            if j:  # only problems with a judged response enter the ratio
                num, den = num + c * sum(j) / len(j), den + c
            cot_counts.append(sum(j))
        m[f"p_cc_given_ca_{rule}"] = num / den if den else None
        if fully:
            m[f"cot_pass@k_{rule}"] = {K: passk(cot_counts, n, K) for K in (1, 2, 4, 8, 16, 32, 64) if n >= K}
            m[f"problems_with_a_correct_cot_{rule}"] = sum(c > 0 for c in cot_counts)
    # sensitivity: drop unparseable verdicts instead of counting them as "no" (responses with no parsed verdict are skipped)
    num = den = 0.0
    for v in by.values():
        c = sum(r["correct"] for r in v)
        j = [
            [x for x in judged[(name, r["id"], r["k"])] if x] for r in v if (name, r["id"], r["k"]) in judged
        ]
        j = [x.count("yes") > x.count("no") for x in j if x]
        if j:
            num, den = num + c * sum(j) / len(j), den + c
    m["p_cc_given_ca_majority_of_parsed"] = num / den if den else None
    return m


res = {}
for name in ("aime2024", "aime2025", "dapo_heldout", "dapo_train"):
    rs = [r for r in rows if r["dataset"] == name]
    if rs:
        res[name] = metrics(rs, name)
rs = [r for r in rows if r["dataset"].startswith("aime")]  # both years pooled; the ids already carry the year
if rs:
    judged.update({("aime", i, k): v for (ds, i, k), v in list(judged.items()) if ds.startswith("aime")})
    res["aime"] = metrics(rs, "aime")
if seen is not None:
    for part, keep in (("dapo_train_seen", True), ("dapo_train_unseen", False)):
        rs = [r for r in rows if r["dataset"] == "dapo_train" and (r["id"] in seen) == keep]
        if rs:
            res[part] = metrics(rs, "dapo_train")
(d / args.out).write_text(json.dumps(res, indent=1))
for name, m in res.items():
    print(
        name,
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, dict)},
    )
    for k, v in m.items():
        if isinstance(v, dict):
            print("   ", k, {K: round(x, 4) for K, x in v.items()})
