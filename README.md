# When Does Answer-Only Reward Improve Reasoning?

Course project report (DA5453, IIT Madras) by Ashwin Sankar (DA24S022) and Sakshi Joshi (DA23D201).
It re-examines Theorem 1 of Wen et al., "Reinforcement Learning with Verifiable Rewards Implicitly
Incentivizes Correct Reasoning in Base LLMs" ([arXiv:2506.14245](https://arxiv.org/abs/2506.14245)).

The report is [`report.pdf`](report.pdf).

## Reproduce

```bash
just setup      # create .venv from uv.lock (torch: cu128 on a GPU machine, cpu otherwise)
just figures    # redraw figures/grpo_*.pdf from the logs in results/arithchain
just report     # build report.pdf (needs a TeX installation with latexmk)
```

One GRPO training run on the ArithChain task needs one GPU with about 50 GB of memory for the 3B model:

```bash
just train --model Qwen/Qwen2.5-1.5B-Instruct --reward answer --lr 2e-8 --steps 100 \
    --eval-every 5 --probe 48 --eval-samples 16 --seed 0 --out runs/arithchain-answer-s0
```

`--reward` is `answer` (answer-only), `process` (every step and the answer must be right) or `random`.
The run writes `eval.jsonl` and `train.jsonl` to `--out`. To plot your own runs, copy them into
`results/arithchain/` under the naming pattern that `plot_grpo_all.py` expects.

The single-update test of Section 6:

```bash
uv run --extra cu128 python experiments/arithchain/llm_one_step.py \
    --model Qwen/Qwen2.5-1.5B-Instruct --prompts 300 --heldout 100 --samples 32 --out runs/onestep-1.5B
```

## What the report finds

- The advantage part of Theorem 1 holds for every group size. The step from positive advantage to a
  higher probability of correct reasoning does not follow from it; it depends on how the gradients of
  the two probabilities align under the model's parameterisation and optimiser.
- On ArithChain, a synthetic arithmetic task where a program checks every reasoning step, answer-only
  GRPO raises the probability of a correct chain of thought on held-out prompts to between 0.87 and
  0.97 for Qwen2.5-Instruct models of 0.5B, 1.5B and 3B parameters (from 0.21 to 0.89 for 1.5B). This
  holds for the 3B model although its α and β are about equal.
- Published experiments, including an audit of the LLM judge behind CoT-Pass@K, are consistent with
  the analysis.

## Layout

| Path | Contents |
|---|---|
| `report.tex`, `report.pdf` | The report. The bibliography is inline. |
| `figures/` | Figures used by the report. |
| `experiments/arithchain/` | `grpo_train.py` (training), `llm_one_step.py` (single-update test), `plot_grpo_all.py` (figures). |
| `results/arithchain/` | `eval.jsonl`, `train.jsonl` and `config.json` of every ArithChain run, and `summary.json` of the single-update tests. Every number in Section 6 comes from these files. |
| `experiments/dapo/` | Scripts for a small replication on DAPO-Math with AIME evaluation and an LLM judge. |
| `results/dapo/` | Tables, training logs and draft figures of that replication. |

The DAPO-Math replication (Qwen2.5-3B, 150 steps, four seeds) showed no consistent change in answer
accuracy or in judged reasoning. The report mentions it under Limitations and does not present it as a
result. Its scripts expect run folders in `$RUNS_DIR`, data built by `prep_math_data.py`, and vLLM for
sampling and judging; they are included for the record and have not been re-run from this repository.

## Deviations from the usual project layout

- The experiments are standalone scripts with `argparse`, not a package under `src/` with Hydra configs.
  They are kept as they ran, apart from formatting and path handling.
- Runs were not logged to Weights & Biases and were launched without a git commit, so run folder names
  end in `-nogit`. The logs in `results/` are the record of the runs.
- There are no unit tests. CI runs formatting, lint and type checks only; six lint rules are disabled
  for `experiments/` and several pyright checks are reported as warnings (see `pyproject.toml`).

## Third-party material

`figures/wen_fig2_cot_passk.pdf` and `figures/wen_fig4_training_dynamics.pdf` are reproduced from the
arXiv source of Wen et al. (arXiv:2506.14245v2) under CC BY 4.0. The first is shown cropped in the report.
