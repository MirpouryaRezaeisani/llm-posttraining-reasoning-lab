# End-to-End LLM Post-Training & Test-Time Compute Scaling Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![PEFT / QLoRA](https://img.shields.io/badge/PEFT-4--bit%20QLoRA-green.svg)](https://github.com/huggingface/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular, reproducible research pipeline investigating the full post-training and inference-time scaling lifecycle on **Qwen2.5-1.5B-Instruct** (`openai/gsm8k`, $N=250$ held-out test problems) on a single **NVIDIA Tesla T4 (16 GB)** GPU:
1. **Stage 1 (Supervised Fine-Tuning):** 4-bit QLoRA (`r=16`) completion-only SFT with ChatML formatting.
2. **Stage 2 (Preference Alignment):** On-policy preference pair generation ($N=341$ clean pairs) comparing **DPO** ($\beta=0.1$) against reference-free **SimPO** ($\beta=2.0, \gamma=0.5$).
3. **Stage 3 (Test-Time Compute Scaling):** Evaluating **Pass@k (Oracle)**, **Majority@k (Self-Consistency)**, **Best-of-k (Outcome Verifier Reranking)**, and **Verifier-Weighted Majority@8** across $k \in \{1, 2, 4, 8\}$.
4. **Stage 4 (Statistical Rigor):** 10,000-resample **95% Bootstrap Confidence Intervals** and paired **Exact McNemar's Tests**.

---

## 1. Main Results

![Post-Training and Test-Time Compute Scaling Results](assets/posttraining_scaling_results.png)

### Master Evaluation Table ($N = 250$ GSM8K Test Queries)

| Method | Stage | Accuracy (%) | 95% Bootstrap CI | Avg Tokens / Query |
| :--- | :--- | :---: | :---: | :---: |
| Base (Zero-Shot Greedy) | Stage 1: Post-Training | 62.80 | `[56.8, 68.8]` | 263.66 |
| SFT (QLoRA r=16) | Stage 1: Post-Training | 49.20 | `[43.2, 55.6]` | 122.42 |
| DPO ($\beta=0.1$) | Stage 2: Alignment | 48.40 | `[42.4, 54.8]` | **108.74** |
| SimPO ($\beta=2.0, \gamma=0.5$) | Stage 2: Alignment | 42.40 | `[36.4, 48.4]` | 151.53 |
| **Base + Majority@8** | Stage 3: Test-Time Compute | **69.60** | `[64.0, 75.2]` | 1881.30 |
| Base + Weighted-Maj@8 | Stage 3: Test-Time Compute | 67.20 | `[61.2, 72.8]` | 1881.30 |
| Base + Best-of-8 (Verifier) | Stage 3: Test-Time Compute | 46.00 | `[40.0, 52.4]` | 1881.30 |
| Base Pass@8 (Oracle) | Stage 3: Oracle Bound | 85.60 | `[81.2, 90.0]` | 1881.30 |
| **DPO + Majority@8** | Stage 3: Test-Time Compute | **62.80** | `[56.8, 68.8]` | **892.64** |
| DPO + Weighted-Maj@8 | Stage 3: Test-Time Compute | 61.20 | `[55.2, 67.2]` | 892.64 |
| DPO + Best-of-8 (Verifier) | Stage 3: Test-Time Compute | 46.00 | `[40.0, 52.4]` | 892.64 |
| DPO Pass@8 (Oracle) | Stage 3: Oracle Bound | 80.40 | `[75.2, 85.2]` | 892.64 |

### Paired McNemar's Exact Significance Tests

| Comparison (A vs. B) | A-Only Correct ($n_{10}$) | B-Only Correct ($n_{01}$) | Discordant Pairs | Exact $p$-value | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_Greedy` vs. `SFT` | 55 | 21 | 76 | `0.000121` | **Yes** |
| `SFT` vs. `DPO_Greedy` | 32 | 30 | 62 | `0.899076` | No |
| `DPO_Greedy` vs. `SimPO_Greedy` | 41 | 26 | 67 | `0.086437` | No |
| `Base_Greedy` vs. `Base_Majority8` | 14 | 31 | 45 | `0.016094` | **Yes** |
| `DPO_Greedy` vs. `DPO_Majority8` | 12 | 48 | 60 | `0.000003` | **Yes** |
| `Base_Majority8` vs. `Base_BestOf8` | 62 | 3 | 65 | `< 0.000001` | **Yes** |
| `Base_Greedy` vs. `DPO_Majority8` | 34 | 34 | 68 | `1.000000` | No |

---

## 2. Key Scientific & Engineering Takeaways

1. **SFT Reasoning Compression ("Alignment Tax"):** Fine-tuning an already instruction-tuned 1.5B model (`Qwen2.5-1.5B-Instruct`) on concise human-written GSM8K solutions compressed output length by **53.6%** (`263.66` $\rightarrow$ `122.42` tokens) and caused a statistically significant drop in greedy accuracy (`62.8%` $\rightarrow$ `49.2%`, $p = 0.000121$).
2. **DPO Stability vs. SimPO Sensitivity in Low-Data Regimes:** On 341 on-policy preference pairs, KL-regularized **DPO ($\beta=0.1$)** achieved **90.0%** preference reward accuracy and further compressed responses to **108.74 tokens/query** (2.2$\times$ faster inference than Base) without degrading SFT accuracy (`48.4%` vs. `49.2%`, $p = 0.899$). Conversely, reference-free **SimPO** suffered from reward instability (`35.0%` preference accuracy) and length drift (`151.53` tokens).
3. **Test-Time Compute Recovers Accuracy at Half the Token Budget:** Scaling inference via **Majority@8** yielded a **+14.4% absolute gain** for DPO (`48.4%` $\rightarrow$ `62.8%`, $p = 3 \times 10^{-6}$) and **+6.8%** for Base (`62.8%` $\rightarrow$ `69.6%`, $p = 0.0161$). Notably, `DPO + Majority@8` matched `Base Greedy` (`62.8%`, $p = 1.0$) while consuming **52.5% fewer tokens** than `Base + Majority@8` (`892.64` vs. `1881.30`).
4. **Verifier Overoptimization / Weak-Judge Failure Mode:** An Outcome Verifier trained on 578 reasoning traces (`Val AUROC = 59.17%`) degraded `Best-of-8` reranking accuracy to **46.0%** ($p < 10^{-6}$ vs. `Majority@8`), empirically demonstrating that training-free self-consistency (`Majority@k`) strictly dominates weak reward-model reranking when verifier training data is limited.

---

## 3. Repository Architecture

```text
llm-posttraining-reasoning-lab/
├── configs/
│   └── experiment.yaml             # Centralized hyperparameters & dataset splits
├── src/
│   ├── data_utils.py               # ChatML formatting & regex answer extraction
│   ├── eval_utils.py               # Batched deterministic generation & JSONL logging
│   ├── train_sft.py                # Stage 1: 4-bit QLoRA completion-only SFT
│   ├── generate_preferences.py     # Stage 2a: On-policy candidate sampling
│   ├── train_preference.py         # Stage 2b: Custom PyTorch DPO vs. SimPO trainer
│   ├── train_verifier.py           # Stage 3a: LoRA Outcome Reward Model (BCE loss)
│   ├── test_time_scaling.py        # Stage 3b: Pass@k, Majority@k, Best-of-N & Weighted-Maj
│   └── statistical_analysis.py     # Stage 4: Bootstrap CIs, McNemar tests & 3-panel plot
├── notebooks/
│   └── run_pipeline_colab.ipynb    # End-to-end execution notebook for Colab T4
├── results/
│   ├── final_benchmark_table.csv
│   ├── phase1_summary.json
│   ├── phase2_summary.json
│   ├── phase3_summary.json
│   ├── phase3_verifier_metrics.json
│   └── phase4_statistical_report.json
├── assets/
│   └── posttraining_scaling_results.png
├── requirements.txt
└── LICENSE
