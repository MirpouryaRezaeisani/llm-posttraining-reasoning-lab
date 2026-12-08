import os
import gc
import json
import time
import yaml
import torch
from collections import Counter, defaultdict
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel
from src.data_utils import load_gsm8k_splits, format_chat_prompt, extract_gold_answer, extract_pred_answer

@torch.no_grad()
def generate_k_candidates(model_tag: str, cfg: dict, test_ds, tokenizer):
    cache_path = f"results/phase3_{model_tag}_samples.jsonl"
    if os.path.exists(cache_path):
        print(f"Reusing cached {model_tag.upper()} samples from {cache_path}")
        return [json.loads(line) for line in open(cache_path)]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    print(f"\n=== Sampling N={cfg['test_time']['num_samples']} reasoning paths for {model_tag.upper()} ===")
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], quantization_config=bnb_cfg, device_map="auto")
    if model_tag != "base":
        model = PeftModel.from_pretrained(model, f"checkpoints/{model_tag}_adapter")
    model.eval()

    tokenizer.padding_side = "left"
    bs = cfg["test_time"]["gen_batch_size"]
    k = cfg["test_time"]["num_samples"]
    questions = [ex["question"] for ex in test_ds]
    golds = [extract_gold_answer(ex["answer"]) for ex in test_ds]

    all_records = []
    t0 = time.time()
    for i in tqdm(range(0, len(questions), bs), desc=f"Sampling {model_tag.upper()}"):
        batch_q = questions[i : i + bs]
        batch_g = golds[i : i + bs]
        prompts = [format_chat_prompt(tokenizer, q) for q in batch_q]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg["test_time"]["max_new_tokens"],
            do_sample=True,
            temperature=cfg["test_time"]["temperature"],
            top_p=cfg["test_time"]["top_p"],
            num_return_sequences=k,
            pad_token_id=tokenizer.pad_token_id,
        )

        for q_idx in range(len(batch_q)):
            cands = []
            for s_idx in range(k):
                out_ids = outputs[q_idx * k + s_idx][prompt_len:]
                resp = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                pred = extract_pred_answer(resp)
                n_toks = int((out_ids != tokenizer.pad_token_id).sum().item())
                cands.append({
                    "pred": pred,
                    "correct": (pred == batch_g[q_idx]) and (batch_g[q_idx] != ""),
                    "tokens": n_toks,
                    "response": resp,
                })
            all_records.append({
                "idx": i + q_idx,
                "prompt": prompts[q_idx],
                "question": batch_q[q_idx],
                "gold": batch_g[q_idx],
                "candidates": cands,
            })

    elapsed = round(time.time() - t0, 1)
    print(f"Finished sampling {model_tag.upper()} in {elapsed}s")

    with open(cache_path, "w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return all_records

@torch.no_grad()
def score_with_verifier(records: list, cfg: dict, tokenizer):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_cls = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=1, quantization_config=bnb_cfg, device_map="auto"
    )
    base_cls.config.pad_token_id = tokenizer.pad_token_id
    verifier = PeftModel.from_pretrained(base_cls, "checkpoints/verifier_adapter")
    verifier.eval()

    tokenizer.padding_side = "left"
    flat_texts = []
    for r in records:
        for c in r["candidates"]:
            flat_texts.append(r["prompt"] + c["response"])

    bs = cfg["test_time"]["score_batch_size"]
    all_scores = []
    for i in tqdm(range(0, len(flat_texts), bs), desc="Verifier Scoring"):
        batch_txt = flat_texts[i : i + bs]
        inputs = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg["verifier"]["max_seq_len"],
        ).to(verifier.device)
        with torch.amp.autocast("cuda"):
            logits = verifier(**inputs).logits.squeeze(-1)
        probs = torch.sigmoid(logits.float()).cpu().tolist()
        all_scores.extend(probs)

    ptr = 0
    for r in records:
        for c in r["candidates"]:
            c["verifier_score"] = round(float(all_scores[ptr]), 4)
            ptr += 1

    del verifier, base_cls
    gc.collect()
    torch.cuda.empty_cache()
    return records

def analyze_scaling(records: list, greedy_acc: float, greedy_tokens: float):
    n_total = len(records)
    results = {
        "greedy_pass1": {"accuracy_pct": greedy_acc, "avg_tokens_per_query": greedy_tokens},
        "pass_at_k": {},
        "majority_at_k": {},
        "best_of_k": {},
    }

    for k in [1, 2, 4, 8]:
        pass_hits, maj_hits, bon_hits = 0, 0, 0
        total_toks = 0

        for r in records:
            sub = r["candidates"][:k]
            gold = r["gold"]
            total_toks += sum(c["tokens"] for c in sub)

            # 1) Pass@k (Oracle coverage)
            if any(c["correct"] for c in sub):
                pass_hits += 1

            # 2) Majority@k (Self-Consistency)
            valid_preds = [c["pred"] for c in sub if c["pred"] != ""]
            maj_pred = Counter(valid_preds).most_common(1)[0][0] if valid_preds else ""
            if maj_pred == gold and gold != "":
                maj_hits += 1

            # 3) Best-of-k (Outcome Verifier Reranking)
            best_cand = max(sub, key=lambda c: c["verifier_score"])
            if best_cand["correct"]:
                bon_hits += 1

        avg_toks = round(total_toks / n_total, 1)
        results["pass_at_k"][f"k={k}"] = {"accuracy_pct": round(pass_hits / n_total * 100.0, 2), "avg_tokens": avg_toks}
        results["majority_at_k"][f"k={k}"] = {"accuracy_pct": round(maj_hits / n_total * 100.0, 2), "avg_tokens": avg_toks}
        results["best_of_k"][f"k={k}"] = {"accuracy_pct": round(bon_hits / n_total * 100.0, 2), "avg_tokens": avg_toks}

    # 4) Verifier-Weighted Majority@8
    w_hits = 0
    for r in records:
        gold = r["gold"]
        score_by_ans = defaultdict(float)
        for c in r["candidates"]:
            if c["pred"] != "":
                score_by_ans[c["pred"]] += c["verifier_score"]
        best_w_pred = max(score_by_ans.items(), key=lambda kv: kv[1])[0] if score_by_ans else ""
        if best_w_pred == gold and gold != "":
            w_hits += 1
    results["weighted_majority_at_8"] = {
        "accuracy_pct": round(w_hits / n_total * 100.0, 2),
        "avg_tokens": results["majority_at_k"]["k=8"]["avg_tokens"],
    }
    return results

def main():
    with open("configs/experiment.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    _, test_ds = load_gsm8k_splits(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with open("results/phase2_summary.json") as f:
        p2 = json.load(f)

    base_records = generate_k_candidates("base", cfg, test_ds, tokenizer)
    dpo_records = generate_k_candidates("dpo", cfg, test_ds, tokenizer)

    print("\n=== Scoring All Candidates with Outcome Verifier ===")
    base_records = score_with_verifier(base_records, cfg, tokenizer)
    dpo_records = score_with_verifier(dpo_records, cfg, tokenizer)

    # Save scored records for Phase 4 statistical analysis
    with open("results/phase3_base_scored.jsonl", "w") as f:
        for r in base_records:
            f.write(json.dumps(r) + "\n")
    with open("results/phase3_dpo_scored.jsonl", "w") as f:
        for r in dpo_records:
            f.write(json.dumps(r) + "\n")

    summary = {
        "base_scaling": analyze_scaling(base_records, p2["base"]["accuracy_pct"], p2["base"]["avg_gen_tokens"]),
        "dpo_scaling": analyze_scaling(dpo_records, p2["dpo"]["accuracy_pct"], p2["dpo"]["avg_gen_tokens"]),
    }
    with open("results/phase3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Phase 3 Complete! Test-Time Compute Scaling Summary ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
