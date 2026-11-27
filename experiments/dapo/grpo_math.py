"""Minimal GRPO on DAPO-Math (adapted from grpo_train.py).

The update is the one Theorem 1 of Wen et al. analyses: on-policy, group-standardised
advantage, one AdamW step per batch, gradient clipped to norm 1, no PPO clipping, no KL.
Arms (--reward): answer (1 iff the extracted final answer equals the integer truth),
random (fair coin flip that ignores the response).
Full-precision checkpoints are saved at --ckpt steps: the updates are far smaller than the
bfloat16 grid spacing, so a bf16 checkpoint would round most of the training away.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from math_common import extract_answer, load
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--out", required=True)
ap.add_argument("--reward", choices=["answer", "random"], default="answer")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--groups", type=int, default=8)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-6)
ap.add_argument("--max-new-tokens", type=int, default=768)
ap.add_argument("--chunk-tokens", type=int, default=2000)  # padded tokens per backward pass
ap.add_argument("--ckpt", type=int, nargs="*", default=[50, 100, 150])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--init", default=None
)  # continue from these weights (AdamW restarts: its state is not saved)
ap.add_argument("--start-step", type=int, default=0)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(vars(args)))
dev = "cuda"
problems = load("dapo_train")
stream = args.seed + 1000 * (args.start_step > 0)  # a continuation draws from a different seed stream
random.seed(stream)
np.random.seed(stream)
torch.manual_seed(stream)
rng = np.random.default_rng(stream)

tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(args.init or args.model, dtype=torch.float32).to(dev)
chats = [
    tok.apply_chat_template(
        [{"role": "user", "content": p["prompt"]}], tokenize=False, add_generation_prompt=True
    )
    for p in problems
]
prompt_ids = [tok(c, add_special_tokens=False).input_ids for c in chats]
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)


@torch.no_grad()
def sample(qs, n):
    """n samples for each prompt index in qs -> list of (q, response ids, R, truncated, parsed)."""
    model.eval()
    enc = tok([chats[q] for q in qs], return_tensors="pt", padding=True).to(dev)
    gen = model.generate(
        **enc,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_new_tokens=args.max_new_tokens,
        num_return_sequences=n,
        pad_token_id=tok.pad_token_id,
    )
    res = []
    for j, ids in enumerate(gen[:, enc.input_ids.shape[1] :].cpu().tolist()):
        q = qs[j // n]
        trunc = tok.eos_token_id not in ids
        if not trunc:
            ids = ids[: ids.index(tok.eos_token_id) + 1]
        ans = extract_answer(tok.decode(ids, skip_special_tokens=True))
        res.append((q, ids, int(ans == problems[q]["answer"]), int(trunc), int(ans is not None)))
    return res


def seq_logp(batch):
    seqs = [prompt_ids[x[0]] + x[1] for x in batch]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id or 0)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.bool)
    for r, (x, s) in enumerate(zip(batch, seqs)):
        ids[r, : len(s)] = torch.tensor(s)
        att[r, : len(s)] = 1
        mask[r, len(prompt_ids[x[0]]) : len(s)] = True
    ids, att, sel = ids.to(dev), att.to(dev), mask[:, 1:].to(dev)
    hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1][sel]
    logits = model.lm_head(hidden).float()  # vocabulary projection at response positions only
    lp = -torch.nn.functional.cross_entropy(logits, ids[:, 1:][sel], reduction="none")
    row = torch.arange(len(seqs), device=dev)[:, None].expand_as(sel)[sel]
    return torch.zeros(len(seqs), device=dev).index_add(0, row, lp)


def chunks(idx):
    """Pack the responses with non-zero advantage, sorted by length, into chunks of <= chunk_tokens padded tokens."""
    idx = sorted(idx, key=lambda i: len(prompt_ids[batch[i][0]]) + len(batch[i][1]))
    cur = []
    for i in idx:
        length = len(prompt_ids[batch[i][0]]) + len(batch[i][1])  # the longest so far, since idx is sorted
        if cur and length * (len(cur) + 1) > args.chunk_tokens:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


t0 = time.time()
for step in range(args.start_step + 1, args.start_step + args.steps + 1):
    qs = rng.choice(len(problems), size=args.groups, replace=False).tolist()
    batch = sample(qs, args.G)
    t_gen = time.time()
    R = np.array([x[2] for x in batch], float).reshape(args.groups, args.G)
    rew = R if args.reward == "answer" else rng.integers(0, 2, R.shape).astype(float)
    sd = rew.std(1, keepdims=True)
    adv = np.where(sd > 0, (rew - rew.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0.0).ravel()
    model.train()
    opt.zero_grad()
    for ch in chunks(
        [i for i in range(len(batch)) if adv[i] != 0]
    ):  # accumulate over the batch, then one step
        w = torch.tensor(adv[ch], device=dev, dtype=torch.float32)
        (-(w * seq_logp([batch[i] for i in ch])).sum() / len(batch)).backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    opt.step()
    rec = {
        "step": step,
        "reward_mean": float(rew.mean()),
        "answer_acc": float(R.mean()),
        "learnable_groups": int((sd > 0).sum()),
        "mean_len": float(np.mean([len(x[1]) for x in batch])),
        "frac_truncated": float(np.mean([x[3] for x in batch])),
        "frac_parsed": float(np.mean([x[4] for x in batch])),
        "grad_norm": gnorm,
        "qids": qs,
        "t_gen": round(t_gen - t0, 1),
        "elapsed": round(time.time() - t0, 1),
    }
    with open(out / "train.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    if step in args.ckpt:
        model.save_pretrained(out / f"ckpt-{step:03d}")
        tok.save_pretrained(out / f"ckpt-{step:03d}")
        print("saved", step, flush=True)
print("done", flush=True)
