"""Minimal GRPO training on ArithChain with exactly checked chains of thought.

Implements the update analysed in the report (Eq. 3 of Wen et al.): on-policy, one
gradient step per batch, group-standardised advantage, no clipping, no KL term.
Arms (--reward):
  answer  reward 1 iff the final answer is right (answer-only RLVR);
  random  reward is a fair coin flip that ignores the response (control);
  process reward 1 iff every intermediate value and the answer are right (upper bound).
Every --eval-every steps the policy is sampled on a fixed probe of training prompts and
on held-out prompts, and P(CA), P(CC), P(CC|CA), alpha, beta are computed exactly.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--out", required=True)
ap.add_argument("--reward", choices=["answer", "random", "process"], default="answer")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--train-prompts", type=int, default=256)
ap.add_argument("--probe", type=int, default=48)
ap.add_argument("--groups", type=int, default=16)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-6)
ap.add_argument("--eval-every", type=int, default=25)
ap.add_argument("--eval-samples", type=int, default=16)
ap.add_argument("--modulus", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(vars(args)))
dev, STEPS = "cuda", 4


def make_problem(rng):
    v = rng.randint(50, 99)
    start, ops, vals = v, [], []
    for _ in range(STEPS):
        kind = rng.choice(["add", "subtract", "multiply by"])
        if kind == "subtract" and v <= 30:
            kind = "add"
        k = (
            rng.randint(3, 9)
            if kind == "multiply by"
            else rng.randint(11, min(99, v - 1) if kind == "subtract" else 99)
        )
        v = v + k if kind == "add" else v - k if kind == "subtract" else v * k
        ops.append(f"{kind} {k}")
        vals.append(v)
    text = f"Start with {start}. " + " ".join(f"Step {i + 1}: {o}." for i, o in enumerate(ops))
    text += (
        f" Finally take the result modulo {args.modulus}.\n"
        f"Write each intermediate value on its own line as 'Step k: value', "
        f"then a last line 'Answer: value' with the result modulo {args.modulus}. Write nothing else.\n"
        f"Example for 'Start with 20. Step 1: add 15. Step 2: multiply by 3. Finally take the result modulo 5.':\n"
        f"Step 1: 35\nStep 2: 105\nAnswer: 0"
    )
    return text, vals, vals[-1] % args.modulus


def label(resp, vals, ans):
    steps = {}
    for line in resp.splitlines():  # the value of a step is the last integer on its first 'Step k:' line
        m = re.match(r"\s*Step\s*(\d+)\s*:(.*)", line)
        nums = re.findall(r"-?\d[\d,]*", m.group(2)) if m else []
        if nums:
            steps.setdefault(int(m.group(1)), nums[-1].replace(",", ""))
    c = int(all(steps.get(i + 1) == str(v) for i, v in enumerate(vals)))
    m = re.search(r"Answer\s*:\s*(-?\d+)", resp)
    return int(m is not None and int(m.group(1)) == ans), c


# The task is fixed by seed 0 so that every arm and seed sees the same problems.
task_rng = random.Random(0)
problems = [make_problem(task_rng) for _ in range(args.train_prompts + args.probe)]
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
chats = [
    tok.apply_chat_template([{"role": "user", "content": p[0]}], tokenize=False, add_generation_prompt=True)
    for p in problems
]
prompt_ids = [tok(c, add_special_tokens=False).input_ids for c in chats]
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)


@torch.no_grad()
def sample(qs, n):
    """n samples for each prompt index in qs -> list of (q, response ids, R, c)."""
    model.eval()
    res = []
    for b in range(0, len(qs), 8):
        chunk = qs[b : b + 8]
        enc = tok([chats[q] for q in chunk], return_tensors="pt", padding=True).to(dev)
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            max_new_tokens=96,
            num_return_sequences=n,
            pad_token_id=tok.pad_token_id,
        )
        for j, ids in enumerate(gen[:, enc.input_ids.shape[1] :].cpu().tolist()):
            q = chunk[j // n]
            if tok.eos_token_id in ids:
                ids = ids[: ids.index(tok.eos_token_id) + 1]
            R, c = label(tok.decode(ids, skip_special_tokens=True), problems[q][1], problems[q][2])
            res.append((q, ids, R, c))
    return res


def seq_logp(batch):
    seqs = [prompt_ids[q] + ids for q, ids, _, _ in batch]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id or 0)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.bool)
    for r, ((q, _, _, _), s) in enumerate(zip(batch, seqs)):
        ids[r, : len(s)] = torch.tensor(s)
        att[r, : len(s)] = 1
        mask[r, len(prompt_ids[q]) : len(s)] = True
    ids, att, sel = ids.to(dev), att.to(dev), mask[:, 1:].to(dev)
    hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1][sel]
    logits = model.lm_head(hidden).float()  # vocabulary projection at response positions only
    lp = -torch.nn.functional.cross_entropy(logits, ids[:, 1:][sel], reduction="none")
    row = torch.arange(len(seqs), device=dev)[:, None].expand_as(sel)[sel]
    return torch.zeros(len(seqs), device=dev).index_add(0, row, lp)


def evaluate(step):
    for split, qs in (
        ("train_probe", list(range(args.probe))),
        ("heldout", list(range(args.train_prompts, args.train_prompts + args.probe))),
    ):
        s = sample(qs, args.eval_samples)
        R = np.array([x[2] for x in s], float)
        c = np.array([x[3] for x in s], float)
        mean = lambda x: float(x.mean()) if len(x) else None  # noqa: E731
        rec = {
            "step": step,
            "split": split,
            "n": len(s),
            "p": mean(R),
            "p_c": mean(c),
            "alpha": mean(R[c == 1]),
            "beta": mean(R[c == 0]),
            "cc_given_ca": mean(c[R == 1]),
            "mean_len": float(np.mean([len(x[1]) for x in s])),
        }
        with open(out / "eval.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


t0 = time.time()
evaluate(0)
for step in range(1, args.steps + 1):
    qs = rng.choice(args.train_prompts, size=args.groups, replace=False).tolist()
    batch = sample(qs, args.G)
    R = np.array([x[2] for x in batch], float).reshape(args.groups, args.G)
    c = np.array([x[3] for x in batch], float).reshape(args.groups, args.G)
    rew = (
        R
        if args.reward == "answer"
        else R * c
        if args.reward == "process"
        else rng.integers(0, 2, R.shape).astype(float)
    )
    sd = rew.std(1, keepdims=True)
    adv = np.where(sd > 0, (rew - rew.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0.0).ravel()
    model.train()
    opt.zero_grad()
    for b in range(
        0, len(batch), 16
    ):  # accumulate the gradient over the whole batch, then one optimiser step
        w = torch.tensor(adv[b : b + 16], device=dev, dtype=torch.float32)
        if (w != 0).any():
            (-(w * seq_logp(batch[b : b + 16])).sum() / len(batch)).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with open(out / "train.jsonl", "a") as f:
        f.write(
            json.dumps(
                {
                    "step": step,
                    "reward_mean": float(rew.mean()),
                    "answer_acc": float(R.mean()),
                    "cot_acc": float(c.mean()),
                    "learnable_groups": int((sd > 0).sum()),
                    "elapsed": round(time.time() - t0),
                }
            )
            + "\n"
        )
    if step % args.eval_every == 0:
        evaluate(step)
print("done", flush=True)
