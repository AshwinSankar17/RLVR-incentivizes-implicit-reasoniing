import glob
import json
import os

B = os.environ.get("RUNS_DIR", "runs")  # directory that holds the run folders
models = [("base", glob.glob(B + "/*-dapo-eval-base-nogit")[0] + "/big")]
for run in sorted(glob.glob(B + "/*-dapo-3B-*-nogit"), key=lambda r: r.split("-dapo-3B-")[1]):
    name = run.split("-dapo-3B-")[1].replace("-lr1e-6-nogit", "")
    for ed in sorted(glob.glob(run + "/eval-ckpt-*/big")):
        models.append((name + "@" + ed.split("ckpt-")[1][:3], ed))
M = {
    n: json.load(open(d + "/big_metrics.json")) for n, d in models if os.path.exists(d + "/big_metrics.json")
}
f = lambda x: "  -  " if x is None else "%.3f" % x
c = lambda x: "[%.3f,%.3f]" % tuple(x) if x else "-"
print(
    "## held-out DAPO (1000 problems x16) | P(CA) [95% CI] #CA probs>0 | diff vs base [CI] | judged probs (3 verdicts) fail | CC|CA maj [CI] any all | diff maj [CI] | parsed trunc tokens"
)
for n, m in M.items():
    x = m.get("dapo_heldout1000")
    if not x:
        continue
    print(
        "%-14s n=%d %s %s %d %d | %s %s | %d(%d) %s | %s %s %s %s | %s %s | %.2f %.2f %.0f"
        % (
            n,
            x["problems"],
            f(x["p_ca"]),
            c(x["p_ca_ci"]),
            x["answer_correct"],
            x["problems_with_a_correct_answer"],
            f(x.get("p_ca_diff")),
            c(x.get("p_ca_diff_ci")),
            x["judged_problems"],
            x["judged_problems_with_3_verdicts"],
            f(x.get("judge_parse_fail_rate")),
            f(x.get("p_cc_given_ca_majority")),
            c(x.get("p_cc_given_ca_majority_ci")),
            f(x.get("p_cc_given_ca_any")),
            f(x.get("p_cc_given_ca_all")),
            f(x.get("p_cc_given_ca_majority_diff")),
            c(x.get("p_cc_given_ca_majority_diff_ci")),
            x["frac_answer_parsed"],
            x["frac_truncated"],
            x["mean_tokens"],
        )
    )
for split in ("aime", "aime2024", "aime2025"):
    print(
        "\n##",
        split,
        "| n/problem P(CA) #CA probs>0 | Pass@K 1..256 || first 64: #CA judged fail | CoT-Pass@K maj 1..64 | any@64 all@64 | probs with CC any/maj/all | CC|CA maj",
    )
    for n, m in M.items():
        x = m.get(split)
        if not x:
            continue
        pk = " ".join("%.3f" % v for v in x["pass@k"].values())
        if "k<64: cot_pass@k_majority" in x:
            ck = " ".join("%.3f" % v for v in x["k<64: cot_pass@k_majority"].values())
            ex = "%.3f %.3f | %d/%d/%d | %.3f" % (
                list(x["k<64: cot_pass@k_any"].values())[-1],
                list(x["k<64: cot_pass@k_all"].values())[-1],
                x["k<64: problems_with_a_correct_cot_any"],
                x["k<64: problems_with_a_correct_cot_majority"],
                x["k<64: problems_with_a_correct_cot_all"],
                x["k<64: p_cc_given_ca_majority"],
            )
        else:
            ck = "-"
            ex = ""
        print(
            "%-14s %d %s %d %d | %s || %d %d %s | %s | %s"
            % (
                n,
                x["samples_per_problem"],
                f(x["p_ca"]),
                x["answer_correct"],
                x["problems_with_a_correct_answer"],
                pk,
                x["k<64: answer_correct"],
                x["k<64: judged_with_3_verdicts"],
                f(x.get("judge_parse_fail_rate")),
                ck,
                ex,
            )
        )
