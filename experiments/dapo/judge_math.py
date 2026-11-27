"""Judge the reasoning of answer-correct responses with DeepSeek-R1-0528-Qwen3-8B (the verifier of Wen et al.).

Prompt: the template of their Appendix A.3 (rule lines and bullets restored from the HTML text).
Each response gets 3 independent verdicts at the model's default sampling settings; the last
\\boxed{yes|no} is parsed, an unparseable verdict counts as "no" and is recorded as null.
AIME: every answer-correct response is judged. DAPO sets: at most --cap randomly chosen
answer-correct responses per problem. Takes several responses.jsonl files, writes judged.jsonl next to each.
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from math_common import load
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TEMPLATE = """You are an expert in mathematics and logical reasoning. Your task is to evaluate the correctness of a solution to a given math problem, with a **strong emphasis on the reasoning process**, not just the final answer.

Below is the **Problem** and the **Solution (Provided by another AI model)**:

---

**Problem**:
{question}

**Solution (Provided by another AI model)**:
{solution}

---

Please perform the following tasks:

1. **Analyze the solution step-by-step**, paying close attention to:
   - Computational accuracy
   - Logical consistency
   - Conceptual understanding
   - Whether the reasoning is valid and complete

2. **Identify any issues or errors in the reasoning**, even if the final answer is correct. Classify them into the following categories (if applicable):
   - **Calculation Error**: Mistakes in arithmetic, algebraic manipulation, or numerical computation.
   - **Logical Error**: Invalid reasoning, flawed logic, or incorrect inference.
   - **Conceptual Error**: Misunderstanding or misuse of mathematical concepts or definitions.
   - **Omission / Incompleteness**: Missing steps, incomplete justification, or not addressing all parts of the question.
   - **Other**: Any other type of error that does not fit into the above categories.

3. **Provide a final judgment** on whether the solution is logically sound and free of errors in reasoning.

Please format your response as follows:

---

**Issues Identified:**
- [Issue 1]: [Classification] - [Brief explanation]
- [Issue 2]: [Classification] - [Brief explanation]
- ...

Let's think step by step and output your final judgment within \\boxed{{}}
\\boxed{{yes}} or \\boxed{{no}}"""
JUDGE = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"

ap = argparse.ArgumentParser()
ap.add_argument("responses", nargs="+")
ap.add_argument("--cap", type=int, default=4)
ap.add_argument("--limit", type=int, default=None)  # responses per file, for smoke tests
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--datasets", default="aime2024,aime2025,dapo_heldout,dapo_train")
ap.add_argument("--dapo-problems", type=int, default=200)  # judge only the first N problems of each DAPO set
ap.add_argument("--aime-k", type=int, default=64)  # judge only samples k < N on AIME
ap.add_argument("--aime-kmin", type=int, default=0)
ap.add_argument("--shard", default="0/1")  # i/n: judge every n-th selected response starting at i
ap.add_argument("--no-think", action="store_true")  # prefill an empty reasoning block (not the paper's usage)
ap.add_argument("--out-name", default="judged.jsonl")
args = ap.parse_args()

questions = {
    p["id"]: p["question"]
    for name in ("aime2024", "aime2025", "dapo_heldout1000", "dapo_train")
    for p in load(name)
}
order = {
    name: {p["id"]: i for i, p in enumerate(load(name))}
    for name in ("dapo_heldout", "dapo_train", "dapo_heldout1000")
}
tok = AutoTokenizer.from_pretrained(JUDGE)
llm = LLM(
    model=JUDGE, max_model_len=args.max_tokens + 4096, max_num_seqs=512, gpu_memory_utilization=0.9, seed=0
)
# The repository has no generation_config.json; its model card gives temperature 0.6, top_p 0.95 as the default.
sp = SamplingParams(n=args.n, temperature=0.6, top_p=0.95, max_tokens=args.max_tokens)
print("judge sampling params", sp, flush=True)

jobs = []  # (file index, row)
for fi, path in enumerate(args.responses):
    rows = [json.loads(line) for line in open(path)]
    rows = [
        r
        for r in rows
        if r["dataset"] in args.datasets.split(",")
        and (
            args.aime_kmin <= r["k"] < args.aime_k
            if r["dataset"].startswith("aime")
            else order[r["dataset"]][r["id"]] < args.dapo_problems
        )
    ]
    by = defaultdict(list)
    for r in rows:
        if r["correct"]:
            by[(r["dataset"], r["id"])].append(r)
    rng = random.Random(0)
    chosen = []
    for (ds, _), rs in sorted(by.items()):
        chosen += rs if ds.startswith("aime") or len(rs) <= args.cap else rng.sample(rs, args.cap)
    si, sn = map(int, args.shard.split("/"))
    jobs += [(fi, r) for r in chosen[: args.limit][si::sn]]
print("responses to judge", len(jobs), flush=True)
prompts = [
    tok.apply_chat_template(
        [{"role": "user", "content": TEMPLATE.format(question=questions[r["id"]], solution=r["text"])}],
        tokenize=False,
        add_generation_prompt=True,
    )
    + ("<think>\n\n</think>\n\n" if args.no_think else "")
    for _, r in jobs
]
files = [open(Path(p).parent / args.out_name, "w") for p in args.responses]
for c in range(
    0, len(jobs), 25
):  # write after every 25 responses so that a time limit loses at most one chunk
    for (fi, r), res in zip(jobs[c : c + 25], llm.generate(prompts[c : c + 25], sp)):
        # vLLM's detokeniser leaves the byte-level BPE markers of this tokenizer in the text; restore them
        texts = [o.text.replace("\u0120", " ").replace("\u010a", "\n") for o in res.outputs]
        verdicts = []
        for t in texts:
            m = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*(yes|no)\s*\}", t, flags=re.I)
            verdicts.append(m[-1].lower() if m else None)
        files[fi].write(
            json.dumps(
                {
                    "dataset": r["dataset"],
                    "id": r["id"],
                    "k": r["k"],
                    "verdicts": verdicts,
                    "judge_tokens": [len(o.token_ids) for o in res.outputs],
                    "judge_finish": [o.finish_reason for o in res.outputs],
                    "judge_text": texts,
                }
            )
            + "\n"
        )
    for f in files:
        f.flush()
    print("chunk done", c, flush=True)
print("done", flush=True)
