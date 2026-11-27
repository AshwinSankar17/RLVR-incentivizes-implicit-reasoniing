"""Figures for the DAPO-Math / AIME replication (Qwen2.5-3B-Instruct, GRPO, lr 1e-6)."""

import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = os.environ.get("RUNS_DIR", "runs")  # directory that holds the run folders
FIG = str(Path(__file__).resolve().parents[2] / "results" / "dapo") + "/"
ARMS = {"answer": ("#0072B2", "answer-only reward"), "random": ("#E69F00", "random reward (control)")}
BASE_COL = "#D55E00"
FINAL = {"answer": 150, "random": 100}  # last checkpoint of each arm
plt.rcParams.update(
    {"font.size": 13, "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False}
)
runs = {arm: sorted(glob.glob(f"{RUNS}/*-dapo-3B-{arm}-s*-lr1e-6-nogit")) for arm in ARMS}
base = json.load(open(glob.glob(f"{RUNS}/*-dapo-eval-base-nogit/metrics.json")[0]))


def metrics(run, step):
    p = f"{run}/eval-ckpt-{step:03d}/metrics.json"
    return json.load(open(p)) if os.path.exists(p) else None


def finish(fig, axes, labels, xlabel, out, ncol=3):
    for ax, lab in zip(axes, labels):
        ax.set_xlabel(xlabel)
        ax.set_title(lab, loc="left", fontsize=12)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIG + out, bbox_inches="tight")
    print("wrote", out)


# (a) per-step training curves
keys = [
    ("answer_acc", "answer accuracy (5-step mean)"),
    ("mean_len", "response length (tokens)"),
    ("learnable_groups", "learnable groups of 8 (5-step mean)"),
]
smooth = lambda y: np.convolve(y, np.ones(5) / 5, mode="valid")  # noqa: E731
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2))
for arm, (col, name) in ARMS.items():
    logs = [[json.loads(line) for line in open(f"{r}/train.jsonl")] for r in runs[arm]]
    for ax, (k, _) in zip(axes, keys):
        for log in logs:
            ax.plot(np.arange(5, len(log) + 1), smooth([x[k] for x in log]), color=col, lw=0.7, alpha=0.45)
        n = min(map(len, logs))
        ax.plot(
            np.arange(5, n + 1),
            np.mean([smooth([x[k] for x in log[:n]]) for log in logs], 0),
            color=col,
            lw=2,
            label=name,
        )
finish(fig, axes, [k[1] for k in keys], "training step", "dapo_train_curves.pdf")


# (b) Pass@K (256 samples per problem) and CoT-Pass@K (judged first 64 samples) on AIME 2024 + 2025 pooled
def big(d):
    p = f"{d}/big/big_metrics.json"
    m = json.load(open(p)) if os.path.exists(p) else None
    return m if m and "aime" in m else None


def curve(m, key):
    return [m["aime"][key][K] for K in m["aime"][key]]


fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True)
series = [("base model", BASE_COL, [big(glob.glob(f"{RUNS}/*-dapo-eval-base-nogit")[0])])]
for arm, (col, name) in ARMS.items():
    series.append(
        (f"{name}, step {FINAL[arm]}", col, [big(f"{r}/eval-ckpt-{FINAL[arm]:03d}") for r in runs[arm]])
    )
for label, col, ms in series:
    ms = [m for m in ms if m and m["aime"]["samples_per_problem"] == 256]
    if not ms:
        continue
    Ks = [int(K) for K in ms[0]["aime"]["pass@k"]]
    for m in ms if len(ms) > 1 else []:
        axes[0].plot(Ks, curve(m, "pass@k"), color=col, lw=0.7, alpha=0.45)
    axes[0].plot(
        Ks, np.mean([curve(m, "pass@k") for m in ms], 0), color=col, lw=2, marker="o", ms=4, label=label
    )
    # CoT-Pass@K only for models whose answer-correct responses among the first 64 samples were all judged
    ms = [
        m
        for m in ms
        if "k<64: cot_pass@k_majority" in m["aime"]
        and m["aime"]["k<64: judged_with_3_verdicts"] == m["aime"]["k<64: answer_correct"]
    ]
    if not ms:
        continue
    Kc = [int(K) for K in ms[0]["aime"]["k<64: cot_pass@k_majority"]]
    mean = {
        rule: np.mean([curve(m, f"k<64: cot_pass@k_{rule}") for m in ms], 0)
        for rule in ("any", "majority", "all")
    }
    for m in ms if len(ms) > 1 else []:
        axes[1].plot(Kc, curve(m, "k<64: cot_pass@k_majority"), color=col, lw=0.7, alpha=0.45)
    axes[1].fill_between(Kc, mean["all"], mean["any"], color=col, alpha=0.18, lw=0)
    axes[1].plot(Kc, mean["majority"], color=col, lw=2, marker="o", ms=4)
for ax in axes:
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
finish(fig, axes, ["Pass@K", "CoT-Pass@K (majority; band: all to any)"], "K", "dapo_passk.pdf")

# (c) P(CA) and judged P(CC|CA) versus training step
keys = [("p_ca", "P(correct answer)"), ("p_cc_given_ca_majority", "judged P(CC | CA), majority")]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True)
for arm, (col, name) in ARMS.items():
    for split, ls, sname in (("dapo_train", "-", "training probe"), ("dapo_heldout", "--", "held-out")):
        for ax, (k, _) in zip(axes, keys):
            per_run = []
            for r in runs[arm]:
                ms = {0: base, **{s: metrics(r, s) for s in (50, 100, 150)}}
                ok = lambda x: (
                    k == "p_ca" or x.get("judged_with_3_verdicts", -1) == x.get("judge_target_responses")
                )  # noqa: E731
                vals = [
                    ms[s][split].get(k) if ms[s] and ok(ms[s][split]) else None for s in (0, 50, 100, 150)
                ]
                per_run.append([np.nan if v is None else v for v in vals])
                ax.plot([0, 50, 100, 150], per_run[-1], color=col, lw=0.7, alpha=0.4, ls=ls)
            ax.plot(
                [0, 50, 100, 150],
                np.nanmean(np.array(per_run, float), 0),
                color=col,
                lw=2,
                ls=ls,
                marker="o",
                ms=4,
                label=f"{name}, {sname}",
            )
for ax in axes:
    ax.set_xticks([0, 50, 100, 150])
    ax.set_ylim(-0.02, 1.02)
finish(fig, axes, [k[1] for k in keys], "training step", "dapo_ccca.pdf", ncol=2)
