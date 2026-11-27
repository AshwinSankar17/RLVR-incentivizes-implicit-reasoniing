"""Sample a model (base or checkpoint) with vLLM on AIME 2024/2025 and the two DAPO sets.

AIME: n=64 per problem. DAPO held-out (200) and the training probe (first 200 training
problems): n=16. Temperature 1.0, top_p 0.7, max_tokens 2048. Prompts are the same chat-template
strings as in training. Writes responses.jsonl: dataset, id, k, text, extracted, correct, n_tokens, finish.
"""

import argparse
import json
from pathlib import Path

from math_common import extract_answer, load
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n-aime", type=int, default=64)
ap.add_argument("--n-dapo", type=int, default=16)
ap.add_argument("--limit", type=int, default=None)  # problems per set, for smoke tests
ap.add_argument("--limit-dapo", type=int, default=None)  # use only the first N problems of each DAPO set
ap.add_argument(
    "--prob-range", default=None
)  # "a:b": only problems a..b-1 of each set (for slices on several GPUs)
ap.add_argument(
    "--k-offset", type=int, default=0
)  # added to the sample index k (slices with different seeds)
ap.add_argument("--out-name", default="responses.jsonl")
ap.add_argument("--sets", default="aime2024,aime2025,dapo_heldout,dapo_train")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
llm = LLM(
    model=args.model,
    dtype="float32",
    max_model_len=4096,
    gpu_memory_utilization=0.9,
    max_num_seqs=1024,
    seed=args.seed,
)
sets = [
    ("aime2024", load("aime2024"), args.n_aime),
    ("aime2025", load("aime2025"), args.n_aime),
    ("dapo_heldout", load("dapo_heldout"), args.n_dapo),
    ("dapo_train", load("dapo_train")[:200], args.n_dapo),
    ("dapo_heldout1000", load("dapo_heldout1000"), args.n_dapo),
]
with open(out / args.out_name, "w") as f:
    for name, probs, n in sets:
        if name not in args.sets.split(","):
            continue
        probs = probs[: args.limit_dapo if name.startswith("dapo") and args.limit_dapo else args.limit]
        if args.prob_range:
            a, b = map(int, args.prob_range.split(":"))
            probs = probs[a:b]
        sp = SamplingParams(
            n=n, temperature=1.0, top_p=0.7, top_k=0, repetition_penalty=1.0, max_tokens=2048, seed=args.seed
        )
        print(name, len(probs), sp, flush=True)
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": p["prompt"]}], tokenize=False, add_generation_prompt=True
            )
            for p in probs
        ]
        for p, res in zip(probs, llm.generate(chats, sp)):
            for k, o in enumerate(res.outputs):
                ans = extract_answer(o.text)
                f.write(
                    json.dumps(
                        {
                            "dataset": name,
                            "id": p["id"],
                            "k": k + args.k_offset,
                            "text": o.text,
                            "extracted": ans,
                            "correct": int(ans == p["answer"]),
                            "n_tokens": len(o.token_ids),
                            "finish": o.finish_reason,
                        }
                    )
                    + "\n"
                )
print("done", flush=True)
