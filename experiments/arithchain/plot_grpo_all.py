"""Figures for the GRPO runs: per-step training curves and held-out evaluation curves."""

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = str(ROOT / "results" / "arithchain")  # eval.jsonl and train.jsonl of each run
FIG = str(ROOT / "figures") + "/"
PAT = "20261127-1200-grpo-1.5B-{arm}-s*-lr2e-8-nogit"  # the lower learning rate resolves the dynamics
ARMS = {
    "answer": ("#0072B2", "answer-only reward"),
    "process": ("#D55E00", "step-checked reward"),
    "random": ("#E69F00", "random reward (control)"),
}
plt.rcParams.update(
    {"font.size": 13, "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False}
)


def load(arm, name):
    return [
        [json.loads(line) for line in open(f"{d}/{name}")]
        for d in sorted(glob.glob(f"{RUNS}/{PAT.format(arm=arm)}"))
    ]


def draw(ax, xs, ys, colour, label):
    ys = np.array(ys, float)
    for y in ys:
        ax.plot(xs, y, color=colour, lw=0.7, alpha=0.45)
    ax.plot(xs, np.nanmean(ys, 0), color=colour, lw=2, label=label)


def finish(fig, axes, labels, xlabel, out):
    for ax, lab in zip(axes, labels):
        ax.set_xlabel(xlabel)
        ax.set_title(lab, loc="left", fontsize=12)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIG + out, bbox_inches="tight")
    print("wrote", out)


# 1. per-step training curves (batch of 16 groups x 8 samples), 5-step moving average
keys = [("reward_mean", "reward received"), ("answer_acc", "answer accuracy"), ("cot_acc", "CoT accuracy")]
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2), sharey=True)
smooth = lambda y: np.convolve(y, np.ones(5) / 5, mode="valid")  # noqa: E731
for arm, (col, name) in ARMS.items():
    runs = load(arm, "train.jsonl")
    n = min(map(len, runs))
    for ax, (k, _) in zip(axes, keys):
        draw(ax, np.arange(5, n + 1), [smooth([r[k] for r in run[:n]]) for run in runs], col, name)
finish(fig, axes, [k[1] for k in keys], "training step", "grpo_train_curves.pdf")

# 2. held-out evaluation curves
keys = [("p", "P(correct answer)"), ("p_c", "P(correct CoT)"), ("cc_given_ca", "P(CC | CA)")]
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2), sharey=True)
for arm, (col, name) in ARMS.items():
    runs = [{r["step"]: r for r in run if r["split"] == "heldout"} for run in load(arm, "eval.jsonl")]
    steps = sorted(set.intersection(*(set(r) for r in runs)))
    for ax, (k, _) in zip(axes, keys):
        draw(ax, steps, [[np.nan if r[t][k] is None else r[t][k] for t in steps] for r in runs], col, name)
finish(fig, axes, [k[1] for k in keys], "training step", "grpo_eval_curves.pdf")

# 3. alpha and beta for the answer-only arm
fig, ax = plt.subplots(figsize=(5.2, 3.3))
runs = [{r["step"]: r for r in run if r["split"] == "heldout"} for run in load("answer", "eval.jsonl")]
steps = sorted(set.intersection(*(set(r) for r in runs)))
for k, col, name in (
    ("alpha", "#0072B2", r"$\alpha$ = P(correct answer | correct CoT)"),
    ("beta", "#D55E00", r"$\beta$ = P(correct answer | incorrect CoT)"),
):
    draw(ax, steps, [[np.nan if r[t][k] is None else r[t][k] for t in steps] for r in runs], col, name)
ax.set_xlabel("training step")
ax.set_ylim(-0.02, 1.02)
ax.grid(axis="y", color="#dddddd", lw=0.6)
ax.legend(frameon=False, fontsize=10, loc="lower right")
fig.tight_layout()
fig.savefig(FIG + "grpo_alpha_beta.pdf", bbox_inches="tight")
print("wrote grpo_alpha_beta.pdf")
