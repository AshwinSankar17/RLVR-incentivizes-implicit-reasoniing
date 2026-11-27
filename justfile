# torch extra for this machine: cu128 where a GPU driver exists, cpu elsewhere (CI, laptops)
extra := `command -v nvidia-smi >/dev/null 2>&1 && echo cu128 || echo cpu`
run := "uv run --extra " + extra

default:
    @just --list

# create .venv from uv.lock and install the git hooks
setup:
    uv sync --extra {{extra}}
    {{run}} pre-commit install

fmt:
    {{run}} ruff format .
    {{run}} ruff check --fix .

lint:
    {{run}} ruff format --check .
    {{run}} ruff check .
    {{run}} pyright

# redraw the ArithChain figures from results/arithchain
figures:
    {{run}} python experiments/arithchain/plot_grpo_all.py

# build report.pdf (needs a TeX installation with latexmk)
report:
    latexmk -pdf -interaction=nonstopmode report.tex
    latexmk -c report.tex

# one ArithChain GRPO run on a GPU: just train --reward answer --out runs/my-run
train *args:
    {{run}} python experiments/arithchain/grpo_train.py {{args}}
