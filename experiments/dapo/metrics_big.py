"""Metrics for the scaled evaluation folders (<eval dir>/big) -> big_metrics.json.

AIME: aime_s1..s4.jsonl give 256 samples per problem (Pass@K up to 256). The verifier was run
on the answer-correct responses among the first 64 samples (aime_s1), so CoT-Pass@K goes to
K = 64; a correct response without all 3 verdicts counts as not verified and the coverage is reported.
Held-out DAPO: held_0..3.jsonl give 1,000 problems x 16 samples. One randomly chosen
answer-correct response per problem was judged for the problems in the judged slices;
P(CC|CA) weights each judged problem by its number of correct responses.
Intervals: 95% percentile bootstrap over problems (2,000 resamples); differences from the base
model are paired over problems.
Usage: python metrics_big.py <base big dir> <model big dir> [...]
"""

import glob
import json
import os
import sys
from collections import defaultdict
from math import comb

import numpy as np

KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RULES = {
    "any": lambda v: v.count("yes") >= 1,
    "majority": lambda v: v.count("yes") >= 2,
    "all": lambda v: v.count("yes") == 3,
}
rng = np.random.default_rng(0)


def read(pattern):
    """Rows of the matching files whose job log ends with 'done' (a running job leaves a partial file)."""
    # judge files are flushed in whole chunks, so with BIG_PARTIAL=1 (after the jobs were stopped) partial ones are read too
    files = [
        f
        for f in sorted(glob.glob(pattern))
        if ("/judged_" in f and os.environ.get("BIG_PARTIAL"))
        or "done" in open(f[:-6].replace("/judged_", "/judge_") + ".log", errors="ignore").read().splitlines()
    ]
    return [json.loads(line) for f in files for line in open(f)]


def passk(cs, n, Ks):
    return {K: float(np.mean([1 - comb(n - c, K) / comb(n, K) for c in cs])) for K in Ks if n >= K}


def ci(stat, n):
    boot = [stat(rng.integers(0, n, n)) for _ in range(2000)]
    boot = [b for b in boot if b is not None]
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def load(d):
    """-> AIME rows, held-out per-problem arrays (c = #correct of n, judged verdict lists), judge stats."""
    out = {"dir": d}
    aime = read(f"{d}/aime_s*.jsonl")
    jud = {(r["id"], r["k"]): r["verdicts"] for r in read(f"{d}/judged_aime_s1_*.jsonl")}
    by = defaultdict(list)
    for r in aime:
        by[r["id"]].append(r)
    out["aime"] = (by, jud)
    held = read(f"{d}/held_*.jsonl")
    hj = {r["id"]: r["verdicts"] for r in read(f"{d}/judged_held_*.jsonl")}
    hb = defaultdict(list)
    for r in held:
        hb[r["id"]].append(r)
    out["held"] = (hb, hj)
    return out


def aime_metrics(by, jud):
    res = {}
    for name, keep in (
        ("aime", lambda i: True),
        ("aime2024", lambda i: i.startswith("aime2024")),
        ("aime2025", lambda i: i.startswith("aime2025")),
    ):
        probs = {i: v for i, v in by.items() if keep(i)}
        if not probs:
            continue
        n = min(len(v) for v in probs.values())
        assert all(len(v) == n for v in probs.values()), "unequal sample counts"
        cs = [sum(r["correct"] for r in v) for v in probs.values()]
        m = {
            "problems": len(probs),
            "samples_per_problem": n,
            "answer_correct": int(sum(cs)),
            "problems_with_a_correct_answer": int(sum(c > 0 for c in cs)),
            "p_ca": float(sum(cs) / (n * len(probs))),
            "mean_tokens": float(np.mean([r["n_tokens"] for v in probs.values() for r in v])),
            "frac_answer_parsed": float(
                np.mean([r["extracted"] is not None for v in probs.values() for r in v])
            ),
            "pass@k": passk(cs, n, KS),
        }
        first = {i: [r for r in v if r["k"] < 64] for i, v in probs.items()}
        correct = [(i, r["k"]) for i, v in first.items() for r in v if r["correct"]]
        done = [x for x in correct if x in jud and len(jud[x]) == 3]
        m["k<64: answer_correct"] = len(correct)
        m["k<64: judged_with_3_verdicts"] = len(done)
        m["k<64: pass@k"] = passk([sum(r["correct"] for r in v) for v in first.values()], 64, KS)
        if done:
            verd = [x for d in done for x in jud[d]]
            m["judge_parse_fail_rate"] = float(np.mean([x is None for x in verd]))
            for rule, f in RULES.items():
                cc = [
                    sum(f(jud[(i, r["k"])]) for r in v if r["correct"] and (i, r["k"]) in jud)
                    for i, v in first.items()
                ]
                m[f"k<64: cot_pass@k_{rule}"] = passk(cc, 64, KS)
                m[f"k<64: problems_with_a_correct_cot_{rule}"] = int(sum(c > 0 for c in cc))
                m[f"k<64: p_cc_given_ca_{rule}"] = float(sum(cc) / len(done))
            pm = [parsed_majority(jud[d]) for d in done]
            m["k<64: p_cc_given_ca_majority_of_parsed"] = (
                float(np.nanmean(pm)) if not np.all(np.isnan(pm)) else None
            )
        res[name] = m
    return res


def held_arrays(hb, hj, ids):
    c = np.array([sum(r["correct"] for r in hb[i]) for i in ids], float)
    n = len(hb[ids[0]])
    j = {rule: np.array([float(f(hj[i])) if i in hj else np.nan for i in ids]) for rule, f in RULES.items()}
    j["majority_of_parsed"] = np.array([parsed_majority(hj[i]) if i in hj else np.nan for i in ids])
    return c, n, j


def parsed_majority(v):  # sensitivity: ignore unparseable verdicts; NaN if none parsed
    v = [x for x in v if x]
    return float(v.count("yes") > v.count("no")) if v else np.nan


def ratio(c, j, idx):  # P(CC|CA) over the judged problems in idx
    cj, jj = c[idx], j[idx]
    ok = ~np.isnan(jj)
    return float((cj[ok] * jj[ok]).sum() / cj[ok].sum()) if cj[ok].sum() > 0 else None


def held_metrics(model, base):
    hb, hj = model["held"]
    ids = sorted(hb)
    c, n, j = held_arrays(hb, hj, ids)
    allidx = np.arange(len(ids))
    need = [i for i in ids if c[ids.index(i)] > 0] if len(ids) < 5000 else []
    m = {
        "problems": len(ids),
        "samples_per_problem": n,
        "answer_correct": int(c.sum()),
        "problems_with_a_correct_answer": int((c > 0).sum()),
        "p_ca": float(c.sum() / (n * len(ids))),
        "p_ca_ci": ci(lambda idx: float(c[idx].sum() / (n * len(idx))), len(ids)),
        "judged_problems": len(hj),
        "judged_problems_with_3_verdicts": sum(len(v) == 3 for v in hj.values()),
        "judge_parse_fail_rate": float(np.mean([x is None for v in hj.values() for x in v])) if hj else None,
        "mean_tokens": float(np.mean([r["n_tokens"] for v in hb.values() for r in v])),
        "frac_answer_parsed": float(np.mean([r["extracted"] is not None for v in hb.values() for r in v])),
        "frac_truncated": float(np.mean([r["finish"] == "length" for v in hb.values() for r in v])),
    }
    del need
    for rule in (*RULES, "majority_of_parsed"):
        if hj:
            m[f"p_cc_given_ca_{rule}"] = ratio(c, j[rule], allidx)
            m[f"p_cc_given_ca_{rule}_ci"] = ci(lambda idx: ratio(c, j[rule], idx), len(ids))
    if base is not None and base is not model:
        bb, bj = base["held"]
        common = [i for i in ids if i in bb]
        c1, _, j1 = held_arrays(hb, hj, common)
        c0, n0, j0 = held_arrays(bb, bj, common)
        k = len(common)
        m["diff_problems"] = k
        m["p_ca_diff"] = float((c1.sum() - c0.sum()) / (n0 * k))
        m["p_ca_diff_ci"] = ci(lambda idx: float((c1[idx].sum() - c0[idx].sum()) / (n0 * len(idx))), k)
        for rule in (*RULES, "majority_of_parsed"):
            if hj and bj:
                d = lambda idx: (
                    None
                    if ratio(c1, j1[rule], idx) is None or ratio(c0, j0[rule], idx) is None  # noqa: E731
                    else ratio(c1, j1[rule], idx) - ratio(c0, j0[rule], idx)
                )
                m[f"p_cc_given_ca_{rule}_diff"] = d(np.arange(k))
                m[f"p_cc_given_ca_{rule}_diff_ci"] = ci(d, k)
    return m


base = load(sys.argv[1])
for d in sys.argv[1:]:
    try:
        model = base if d == sys.argv[1] else load(d)
        res = {}
        if model["aime"][0]:
            res.update(aime_metrics(*model["aime"]))
        if model["held"][0]:
            res["dapo_heldout1000"] = held_metrics(model, base)
        json.dump(res, open(f"{d}/big_metrics.json", "w"), indent=1)
        print("wrote", d)
    except Exception as e:  # report and go on to the next model
        print("FAILED", d, repr(e))
