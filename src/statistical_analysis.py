import os
import json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f]

def bootstrap_ci(arr, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)

def mcnemar_exact(corr_a, corr_b):
    a = np.asarray(corr_a, dtype=bool)
    b = np.asarray(corr_b, dtype=bool)
    # n10: A right & B wrong; n01: A wrong & B right
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    discordant = n10 + n01
    pval = float(binomtest(n10, discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "a_only_correct": n10,
        "b_only_correct": n01,
        "discordant_pairs": discordant,
        "p_value": round(pval, 6),
        "significant_0_05": bool(pval < 0.05),
    }

def extract_per_query_outcomes(scored_records, k: int = 8):
    pass_arr, maj_arr, bon_arr, wmaj_arr, tok_arr = [], [], [], [], []
    for r in scored_records:
        sub = r["candidates"][:k]
        gold = r["gold"]
        tok_arr.append(sum(c["tokens"] for c in sub))

        pass_arr.append(1 if any(c["correct"] for c in sub) else 0)

        valid_preds = [c["pred"] for c in sub if c["pred"] != ""]
        maj_pred = Counter(valid_preds).most_common(1)[0][0] if valid_preds else ""
        maj_arr.append(1 if (maj_pred == gold and gold != "") else 0)

        best_cand = max(sub, key=lambda c: c["verifier_score"])
        bon_arr.append(1 if best_cand["correct"] else 0)

        score_by_ans = defaultdict(float)
        for c in sub:
            if c["pred"] != "":
                score_by_ans[c["pred"]] += c["verifier_score"]
        wmaj_pred = max(score_by_ans.items(), key=lambda kv: kv[1])[0] if score_by_ans else ""
        wmaj_arr.append(1 if (wmaj_pred == gold and gold != "") else 0)

    return {
        "pass": np.array(pass_arr),
        "majority": np.array(maj_arr),
        "best_of_n": np.array(bon_arr),
        "weighted_majority": np.array(wmaj_arr),
        "tokens": np.array(tok_arr),
    }

def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    base_p1 = load_jsonl("results/phase1_base_preds.jsonl")
    sft_p1 = load_jsonl("results/phase1_sft_preds.jsonl")
    dpo_p2 = load_jsonl("results/phase2_dpo_preds.jsonl")
    simpo_p2 = load_jsonl("results/phase2_simpo_preds.jsonl")

    base_p3 = load_jsonl("results/phase3_base_scored.jsonl")
    dpo_p3 = load_jsonl("results/phase3_dpo_scored.jsonl")

    with open("results/phase2_summary.json") as f:
        p2_sum = json.load(f)
    with open("results/phase3_summary.json") as f:
        p3_sum = json.load(f)

    # Per-query binary correctness arrays (N=250)
    c_base = np.array([int(r["correct"]) for r in base_p1])
    c_sft = np.array([int(r["correct"]) for r in sft_p1])
    c_dpo = np.array([int(r["correct"]) for r in dpo_p2])
    c_simpo = np.array([int(r["correct"]) for r in simpo_p2])

    t_base = np.array([r["gen_tokens"] for r in base_p1])
    t_sft = np.array([r["gen_tokens"] for r in sft_p1])
    t_dpo = np.array([r["gen_tokens"] for r in dpo_p2])
    t_simpo = np.array([r["gen_tokens"] for r in simpo_p2])

    base_k8 = extract_per_query_outcomes(base_p3, k=8)
    dpo_k8 = extract_per_query_outcomes(dpo_p3, k=8)

    # 1) Summary Table with 95% Bootstrap CIs
    rows = []
    configs = [
        ("Base (Zero-Shot Greedy)", "Stage 1: Post-Training", c_base, t_base),
        ("SFT (QLoRA r=16)", "Stage 1: Post-Training", c_sft, t_sft),
        ("DPO (beta=0.1)", "Stage 2: Alignment", c_dpo, t_dpo),
        ("SimPO (beta=2.0, gamma=0.5)", "Stage 2: Alignment", c_simpo, t_simpo),
        ("Base + Majority@8", "Stage 3: Test-Time Compute", base_k8["majority"], base_k8["tokens"]),
        ("Base + Weighted-Maj@8", "Stage 3: Test-Time Compute", base_k8["weighted_majority"], base_k8["tokens"]),
        ("Base + Best-of-8 (Verifier)", "Stage 3: Test-Time Compute", base_k8["best_of_n"], base_k8["tokens"]),
        ("Base Pass@8 (Oracle)", "Stage 3: Oracle Bound", base_k8["pass"], base_k8["tokens"]),
        ("DPO + Majority@8", "Stage 3: Test-Time Compute", dpo_k8["majority"], dpo_k8["tokens"]),
        ("DPO + Weighted-Maj@8", "Stage 3: Test-Time Compute", dpo_k8["weighted_majority"], dpo_k8["tokens"]),
        ("DPO + Best-of-8 (Verifier)", "Stage 3: Test-Time Compute", dpo_k8["best_of_n"], dpo_k8["tokens"]),
        ("DPO Pass@8 (Oracle)", "Stage 3: Oracle Bound", dpo_k8["pass"], dpo_k8["tokens"]),
    ]

    for name, stage, corr_arr, tok_arr in configs:
        acc, lo, hi = bootstrap_ci(corr_arr * 100.0)
        avg_tok, _, _ = bootstrap_ci(tok_arr)
        rows.append({
            "Method": name,
            "Stage": stage,
            "Accuracy (%)": acc,
            "95% Bootstrap CI": f"[{lo}, {hi}]",
            "ci_low": lo,
            "ci_high": hi,
            "Avg Tokens / Query": avg_tok,
        })

    df_summary = pd.DataFrame(rows)
    df_summary.to_csv("results/final_benchmark_table.csv", index=False)

    # 2) Paired McNemar Significance Tests
    mcnemar_tests = {
        "Base_Greedy_vs_SFT": mcnemar_exact(c_base, c_sft),
        "SFT_vs_DPO_Greedy": mcnemar_exact(c_sft, c_dpo),
        "DPO_Greedy_vs_SimPO_Greedy": mcnemar_exact(c_dpo, c_simpo),
        "Base_Greedy_vs_Base_Majority8": mcnemar_exact(c_base, base_k8["majority"]),
        "DPO_Greedy_vs_DPO_Majority8": mcnemar_exact(c_dpo, dpo_k8["majority"]),
        "Base_Majority8_vs_Base_BestOf8": mcnemar_exact(base_k8["majority"], base_k8["best_of_n"]),
        "Base_Greedy_vs_DPO_Majority8": mcnemar_exact(c_base, dpo_k8["majority"]),
    }

    with open("results/phase4_statistical_report.json", "w") as f:
        json.dump({"mcnemar_tests": mcnemar_tests, "summary_rows": rows}, f, indent=2)

    print("=== Final Master Table (Paste into README.md) ===")
    print(df_summary[["Method", "Stage", "Accuracy (%)", "95% Bootstrap CI", "Avg Tokens / Query"]].to_markdown(index=False))

    print("\n=== Paired McNemar's Exact Significance Tests ===")
    mc_df = pd.DataFrame([{"Comparison": k, **v} for k, v in mcnemar_tests.items()])
    print(mc_df.to_markdown(index=False))

    # 3) Publication-Grade 3-Panel Figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), dpi=160)

    # Panel A: Post-Training Stages (Accuracy + 95% CI vs Token Compression)
    p12_names = ["Base\n(Zero-Shot)", "SFT\n(QLoRA)", "DPO\n(beta=0.1)", "SimPO\n(beta=2.0)"]
    p12_accs = [df_summary.loc[i, "Accuracy (%)"] for i in range(4)]
    p12_err_lo = [df_summary.loc[i, "Accuracy (%)"] - df_summary.loc[i, "ci_low"] for i in range(4)]
    p12_err_hi = [df_summary.loc[i, "ci_high"] - df_summary.loc[i, "Accuracy (%)"] for i in range(4)]
    p12_toks = [df_summary.loc[i, "Avg Tokens / Query"] for i in range(4)]

    colors_a = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    bars = axes[0].bar(p12_names, p12_accs, yerr=[p12_err_lo, p12_err_hi], capsize=5, color=colors_a, alpha=0.9, edgecolor="black", linewidth=0.7)
    axes[0].set_ylim(0, 82)
    axes[0].set_ylabel("GSM8K Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("A. Post-Training Alignment Stages (95% CI)", fontsize=11.5, fontweight="bold")
    for bar, acc, tok in zip(bars, p12_accs, p12_toks):
        axes[0].text(bar.get_x() + bar.get_width() / 2, acc + 6.5, f"{acc}%\n({int(tok)} tok)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Test-Time Compute Scaling Curves (k = 1, 2, 4, 8)
    ks = [1, 2, 4, 8]
    b_pass = [p3_sum["base_scaling"]["pass_at_k"][f"k={k}"]["accuracy_pct"] for k in ks]
    b_maj = [p3_sum["base_scaling"]["majority_at_k"][f"k={k}"]["accuracy_pct"] for k in ks]
    b_bon = [p3_sum["base_scaling"]["best_of_k"][f"k={k}"]["accuracy_pct"] for k in ks]
    d_pass = [p3_sum["dpo_scaling"]["pass_at_k"][f"k={k}"]["accuracy_pct"] for k in ks]
    d_maj = [p3_sum["dpo_scaling"]["majority_at_k"][f"k={k}"]["accuracy_pct"] for k in ks]

    axes[1].plot(ks, b_pass, "o--", color="#264653", linewidth=1.8, label="Base Pass@k (Oracle)")
    axes[1].plot(ks, d_pass, "s--", color="#e76f51", linewidth=1.8, label="DPO Pass@k (Oracle)")
    axes[1].plot(ks, b_maj, "o-", color="#2a9d8f", linewidth=2.4, label="Base Majority@k")
    axes[1].plot(ks, d_maj, "s-", color="#f4a261", linewidth=2.4, label="DPO Majority@k")
    axes[1].plot(ks, b_bon, "^:", color="#6d597a", linewidth=1.8, label="Base Best-of-k (Weak RM)")
    axes[1].set_xticks(ks)
    axes[1].set_xlabel("Number of Sampled Paths (k)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("GSM8K Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylim(38, 92)
    axes[1].set_title("B. Test-Time Compute Scaling (k = 1..8)", fontsize=11.5, fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper left")

    # Panel C: Compute-Accuracy Pareto Frontier (Tokens vs Accuracy)
    pareto_pts = [
        ("DPO Greedy", df_summary.loc[2, "Avg Tokens / Query"], df_summary.loc[2, "Accuracy (%)"], "#e76f51", "s"),
        ("SFT Greedy", df_summary.loc[1, "Avg Tokens / Query"], df_summary.loc[1, "Accuracy (%)"], "#2a9d8f", "o"),
        ("Base Greedy", df_summary.loc[0, "Avg Tokens / Query"], df_summary.loc[0, "Accuracy (%)"], "#264653", "D"),
        ("DPO Maj@4", p3_sum["dpo_scaling"]["majority_at_k"]["k=4"]["avg_tokens"], p3_sum["dpo_scaling"]["majority_at_k"]["k=4"]["accuracy_pct"], "#f4a261", "^"),
        ("DPO Maj@8", df_summary.loc[8, "Avg Tokens / Query"], df_summary.loc[8, "Accuracy (%)"], "#e63946", "P"),
        ("Base Maj@4", p3_sum["base_scaling"]["majority_at_k"]["k=4"]["avg_tokens"], p3_sum["base_scaling"]["majority_at_k"]["k=4"]["accuracy_pct"], "#457b9d", "v"),
        ("Base Maj@8", df_summary.loc[4, "Avg Tokens / Query"], df_summary.loc[4, "Accuracy (%)"], "#1d3557", "*"),
    ]
    for label, x_tok, y_acc, col, mk in pareto_pts:
        axes[2].scatter(x_tok, y_acc, color=col, marker=mk, s=110, zorder=4, edgecolors="black", linewidth=0.7)
        offset_y = 1.4 if "Maj@8" not in label else -2.6
        axes[2].annotate(f"{label}\n({y_acc}%)", (x_tok, y_acc), textcoords="offset points", xytext=(0, offset_y * 5), ha="center", fontsize=8, fontweight="bold")

    axes[2].set_xscale("log")
    axes[2].set_xlabel("Total Generated Tokens / Query (Log Scale)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("GSM8K Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylim(44, 75)
    axes[2].set_xlim(80, 2600)
    axes[2].set_title("C. Inference Compute-Accuracy Pareto Frontier", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    out_fig = "assets/posttraining_scaling_results.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.show()
    print(f"\nSaved publication figure to {out_fig}")

if __name__ == "__main__":
    main()
