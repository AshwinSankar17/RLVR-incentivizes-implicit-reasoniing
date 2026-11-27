import glob
import json
import os

B = os.environ.get("RUNS_DIR", "runs")  # directory that holds the run folders
f = lambda x: "  -  " if x is None else "%.3f" % x
models = [("base", glob.glob(B + "/*-dapo-eval-base-nogit")[0])]
for run in sorted(glob.glob(B + "/*-dapo-3B-*-nogit"), key=lambda r: r.split("-dapo-3B-")[1]):
    name = run.split("-dapo-3B-")[1].replace("-lr1e-6-nogit", "")
    for ed in sorted(glob.glob(run + "/eval-ckpt-*")):
        models.append((name + "@" + ed[-3:], ed))
M = {n: json.load(open(d + "/metrics.json")) for n, d in models if os.path.exists(d + "/metrics.json")}
for split in ("dapo_train", "dapo_train_seen", "dapo_train_unseen", "dapo_heldout"):
    print(
        "\n##",
        split,
        "| model  probs samples  P(CA) #CA | judged  fail  CC|CA any maj all | parsed trunc tokens",
    )
    for n, m in M.items():
        if split not in m:
            continue
        x = m[split]
        print(
            "%-16s %3d %5d  %s %4d | %7s %s  %s %s %s | %.2f %.2f %4.0f"
            % (
                n,
                x["problems"],
                x["samples"],
                f(x["p_ca"]),
                x["answer_correct"],
                "%s/%s" % (x.get("judged_with_3_verdicts", "-"), x.get("judge_target_responses", "-")),
                f(x.get("judge_parse_fail_rate")),
                f(x.get("p_cc_given_ca_any")),
                f(x.get("p_cc_given_ca_majority")),
                f(x.get("p_cc_given_ca_all")) + " mp=" + f(x.get("p_cc_given_ca_majority_of_parsed")),
                x["frac_answer_parsed"],
                x["frac_truncated"],
                x["mean_tokens"],
            )
        )
for split in ("aime", "aime2024", "aime2025"):
    print(
        "\n##",
        split,
        "| model  P(CA) #CA probs>0 | Pass@1,2,4,8,16,32 | judged fail | CoT-Pass@K majority (1..32) | any@32 all@32 | #probs with CC (any/maj/all)",
    )
    for n, m in M.items():
        if split not in m:
            continue
        x = m[split]
        pk = " ".join("%.3f" % v for v in x["pass@k"].values())
        if "cot_pass@k_majority" in x:
            ck = " ".join("%.3f" % v for v in x["cot_pass@k_majority"].values())
            extra = "%.3f %.3f | %d/%d/%d" % (
                list(x["cot_pass@k_any"].values())[-1],
                list(x["cot_pass@k_all"].values())[-1],
                x["problems_with_a_correct_cot_any"],
                x["problems_with_a_correct_cot_majority"],
                x["problems_with_a_correct_cot_all"],
            )
        else:
            ck = "not judged"
            extra = ""
        print(
            "%-16s %s %4d %2d | %s | %7s %s | %s | %s | tok %4.0f"
            % (
                n,
                f(x["p_ca"]),
                x["answer_correct"],
                x["problems_with_a_correct_answer"],
                pk,
                "%s/%s" % (x.get("judged_with_3_verdicts", "-"), x.get("judge_target_responses", "-")),
                f(x.get("judge_parse_fail_rate")),
                ck,
                extra,
                x["mean_tokens"],
            )
        )
