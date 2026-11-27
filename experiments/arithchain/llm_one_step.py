"""One GRPO step on a small LLM, with exactly checkable chains of thought.

Question: does one answer-only GRPO update raise P(correct CoT), and does it raise
the share of sound reasoning among correct answers, P(CC|CA)?

Task (ArithChain): apply 4 arithmetic steps to a start value, write each intermediate
value, then give the result modulo M. c=1 iff every intermediate value is right;
R=1 iff the final answer is right. A blind guess is right with probability 1/M.

Procedure per model:
  A. sample N responses per prompt at temperature 1 and label them;
  B. compute the GRPO gradient g (advantage = per-prompt standardised reward) on the
     training prompts, over all parameters, by one weighted backward pass per batch;
  C. apply theta' = theta + eta * g (SGD) or eta * sign(g) (first Adam step), re-score
     the same samples, and estimate the new probabilities by self-normalised
     importance weights exp(log pi' - log pi), on training and held-out prompts.
Predictions under test: Theorem 1 of Wen et al. says p_c rises when alpha > beta.
Reward-measurable dynamics say P(CC|CA) does not move. Held-out change needs sharing.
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
ap.add_argument("--prompts", type=int, default=200)
ap.add_argument("--heldout", type=int, default=60)
ap.add_argument("--samples", type=int, default=32)
ap.add_argument("--modulus", type=int, default=5)
ap.add_argument("--gen-batch", type=int, default=8)
ap.add_argument("--score-batch", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
dev = "cuda"
STEPS = 4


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


tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
model.eval()
rng = random.Random(args.seed)
problems = [make_problem(rng) for _ in range(args.prompts + args.heldout)]
chats = [
    tok.apply_chat_template([{"role": "user", "content": p[0]}], tokenize=False, add_generation_prompt=True)
    for p in problems
]

# ---- A. sample --------------------------------------------------------------
t0 = time.time()
rows = []  # dicts: pid, ids (response token ids incl. eos), text, R, c
for b in range(0, len(chats), args.gen_batch):
    batch = chats[b : b + args.gen_batch]
    enc = tok(batch, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            max_new_tokens=96,
            num_return_sequences=args.samples,
            pad_token_id=tok.pad_token_id,
        )
    new = gen[:, enc.input_ids.shape[1] :].cpu()
    for j, ids in enumerate(new):
        q = b + j // args.samples
        ids = ids.tolist()
        if tok.eos_token_id in ids:
            ids = ids[: ids.index(tok.eos_token_id) + 1]
        while ids and ids[-1] == tok.pad_token_id and tok.pad_token_id != tok.eos_token_id:
            ids.pop()
        text = tok.decode(ids, skip_special_tokens=True)
        R, c = label(text, problems[q][1], problems[q][2])
        rows.append({"pid": q, "ids": ids, "text": text, "R": R, "c": c})
print(f"sampled {len(rows)} responses in {time.time() - t0:.0f}s", flush=True)

prompt_ids = [tok(c, add_special_tokens=False).input_ids for c in chats]


def batches():
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]) + len(prompt_ids[rows[i]["pid"]]))
    for b in range(0, len(order), args.score_batch):
        idx = order[b : b + args.score_batch]
        seqs = [prompt_ids[rows[i]["pid"]] + rows[i]["ids"] for i in idx]
        L = max(map(len, seqs))
        ids = torch.full((len(idx), L), tok.pad_token_id or 0)
        mask = torch.zeros((len(idx), L))
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, (i, s) in enumerate(zip(idx, seqs)):
            ids[r, : len(s)] = torch.tensor(s)
            att[r, : len(s)] = 1
            mask[r, len(prompt_ids[rows[i]["pid"]]) : len(s)] = 1  # response tokens only
        yield idx, ids.to(dev), att.to(dev), mask.to(dev)


def seq_logp(ids, att, mask):
    sel = mask[
        :, 1:
    ].bool()  # score response positions only: full-vocabulary log-softmax elsewhere wastes memory
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1][sel].float()
    lp = -torch.nn.functional.cross_entropy(logits, ids[:, 1:][sel], reduction="none")
    row = torch.arange(ids.shape[0], device=dev)[:, None].expand_as(sel)[sel]
    return torch.zeros(ids.shape[0], device=dev).index_add(0, row, lp)


def score_all():
    res = np.zeros(len(rows))
    with torch.no_grad():
        for idx, ids, att, mask in batches():
            res[idx] = seq_logp(ids, att, mask).double().cpu().numpy()
    return res


logp0 = score_all()
pid = np.array([r["pid"] for r in rows])
R = np.array([r["R"] for r in rows], float)
c = np.array([r["c"] for r in rows], float)
train = pid < args.prompts
# Training prompts: even-numbered samples build the gradient, odd-numbered ones evaluate it,
# so the estimated change is not biased by fitting the samples it is measured on.
grad_half = train & (np.arange(len(rows)) % 2 == 0)
eval_rows = ~grad_half

# ---- B. GRPO gradient on training prompts ------------------------------------
adv = np.zeros(len(rows))
for q in range(args.prompts):
    m = (pid == q) & grad_half
    sd = R[m].std()
    if sd > 0:
        adv[m] = (R[m] - R[m].mean()) / sd
model.zero_grad()
t0 = time.time()
for idx, ids, att, mask in batches():
    w = torch.tensor(adv[idx], device=dev, dtype=torch.float32)
    if (w != 0).any():
        (-(w * seq_logp(ids, att, mask)).sum() / grad_half.sum()).backward()  # ascent direction is -grad
params = [p for p in model.parameters() if p.grad is not None]
grads = [-p.grad.detach().clone() for p in params]
gnorm = float(torch.sqrt(sum((g.double() ** 2).sum() for g in grads)))
n_learn = int((np.array([R[(pid == q) & grad_half].std() for q in range(args.prompts)]) > 0).sum())
print(f"gradient done in {time.time() - t0:.0f}s, norm {gnorm:.4g}, learnable prompts {n_learn}", flush=True)
model.zero_grad()


# ---- C. apply a step, re-score, importance-weight ----------------------------
def stats(wts, sel):
    """Per-prompt self-normalised estimates for the prompts in `sel`."""
    o = {k: [] for k in ("p", "p_c", "cc_given_ca", "ess")}
    for q in sel:
        m = (pid == q) & eval_rows
        w = wts[m] / wts[m].sum()
        p = float(w @ R[m])
        o["p"].append(p)
        o["p_c"].append(float(w @ c[m]))
        o["cc_given_ca"].append(float(w @ (R[m] * c[m])) / p if p > 0 else np.nan)
        o["ess"].append(1 / float((w**2).sum()) / m.sum())
    return {k: np.array(v) for k, v in o.items()}


def summarise(wts, sel, base):
    s = stats(wts, sel)
    res = {}
    brng = np.random.default_rng(0)
    for k in ("p", "p_c", "cc_given_ca"):
        d = s[k] - base[k]
        d = d[~np.isnan(d)]
        boot = [d[brng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[k] = {
            "delta": float(d.mean()),
            "lo": float(np.quantile(boot, 0.025)),
            "hi": float(np.quantile(boot, 0.975)),
            "n": int(len(d)),
        }
    res["ess_frac"] = float(s["ess"].mean())
    return res


def pooled(sel):
    Rm, cm, lp = R[sel], c[sel], logp0[sel]
    sound, lucky = (Rm == 1) & (cm == 1), (Rm == 1) & (cm == 0)
    mean = lambda x: float(x.mean()) if len(x) else None  # noqa: E731
    return {
        "n": int(sel.sum()),
        "p": mean(Rm),
        "p_c": mean(cm),
        "alpha": mean(Rm[cm == 1]),
        "beta": mean(Rm[cm == 0]),
        "cc_given_ca": mean(cm[Rm == 1]),
        "logp_sound": mean(lp[sound]),
        "logp_lucky": mean(lp[lucky]),
        "n_sound": int(sound.sum()),
        "n_lucky": int(lucky.sum()),
        "n_slip": int(((Rm == 0) & (cm == 1)).sum()),
    }


tr_q, ho_q = range(args.prompts), range(args.prompts, args.prompts + args.heldout)
ones = np.ones(len(rows))
base_tr, base_ho = stats(ones, tr_q), stats(ones, ho_q)
summary = {
    "model": args.model,
    "settings": vars(args),
    "grad_norm": gnorm,
    "learnable_prompts": n_learn,
    "base": {"train": pooled(train), "train_eval_half": pooled(train & eval_rows), "heldout": pooled(~train)},
    "steps": [],
}
print("base", json.dumps(summary["base"]), flush=True)

for opt, etas in (("sgd", [1e-4, 3e-4, 1e-3, 3e-3]), ("sign", [3e-8, 1e-7, 3e-7, 1e-6])):
    for eta in etas:
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(g / gnorm * eta if opt == "sgd" else torch.sign(g) * eta)
        dl = score_all() - logp0
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.sub_(g / gnorm * eta if opt == "sgd" else torch.sign(g) * eta)
        wts = np.exp(dl - dl.max())
        rec = {
            "opt": opt,
            "eta": eta,
            "mean_abs_dlogp": float(np.abs(dl).mean()),
            "train": summarise(wts, tr_q, base_tr),
            "heldout": summarise(wts, ho_q, base_ho),
        }
        summary["steps"].append(rec)
        print(json.dumps(rec), flush=True)

(out / "summary.json").write_text(json.dumps(summary, indent=1))
with open(out / "samples.jsonl", "w") as f:
    for r, lp in zip(rows, logp0):
        f.write(
            json.dumps({"pid": r["pid"], "text": r["text"], "R": r["R"], "c": r["c"], "logp": float(lp)})
            + "\n"
        )
print("wrote", out, flush=True)
