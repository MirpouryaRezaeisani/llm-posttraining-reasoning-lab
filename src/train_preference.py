import os
import gc
import json
import time
import math
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import PeftModel
from src.data_utils import load_gsm8k_splits
from src.eval_utils import evaluate_gsm8k

class PreferenceDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 512):
        self.items = []
        eos = tokenizer.eos_token or ""
        with open(jsonl_path) as f:
            for line in f:
                row = json.loads(line)
                p_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(row["chosen"] + eos, add_special_tokens=False)["input_ids"]
                r_ids = tokenizer(row["rejected"] + eos, add_special_tokens=False)["input_ids"]

                chosen_ids = (p_ids + c_ids)[:max_len]
                chosen_mask = ([0] * len(p_ids) + [1] * len(c_ids))[:max_len]

                rejected_ids = (p_ids + r_ids)[:max_len]
                rejected_mask = ([0] * len(p_ids) + [1] * len(r_ids))[:max_len]

                if sum(chosen_mask) > 0 and sum(rejected_mask) > 0:
                    self.items.append({
                        "chosen_ids": chosen_ids,
                        "chosen_mask": chosen_mask,
                        "rejected_ids": rejected_ids,
                        "rejected_mask": rejected_mask,
                    })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

def collate_pref(batch, pad_id: int):
    def pad_seq(seqs, masks):
        max_l = max(len(s) for s in seqs)
        out_ids, out_attn, out_comp = [], [], []
        for s, m in zip(seqs, masks):
            pad_len = max_l - len(s)
            out_ids.append(s + [pad_id] * pad_len)
            out_attn.append([1] * len(s) + [0] * pad_len)
            out_comp.append(m + [0] * pad_len)
        return (
            torch.tensor(out_ids, dtype=torch.long),
            torch.tensor(out_attn, dtype=torch.long),
            torch.tensor(out_comp, dtype=torch.float32),
        )

    c_ids, c_attn, c_comp = pad_seq([b["chosen_ids"] for b in batch], [b["chosen_mask"] for b in batch])
    r_ids, r_attn, r_comp = pad_seq([b["rejected_ids"] for b in batch], [b["rejected_mask"] for b in batch])
    out = {
        "chosen_ids": c_ids, "chosen_attn": c_attn, "chosen_comp": c_comp,
        "rejected_ids": r_ids, "rejected_attn": r_attn, "rejected_comp": r_comp,
    }
    if "ref_c_logp" in batch[0]:
        out["ref_c_logp"] = torch.tensor([b["ref_c_logp"] for b in batch], dtype=torch.float32)
        out["ref_r_logp"] = torch.tensor([b["ref_r_logp"] for b in batch], dtype=torch.float32)
    return out

def get_seq_logps(model, input_ids, attention_mask, comp_mask):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = comp_mask[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)
    seq_logps = (token_logps * shift_mask).sum(dim=1)
    lengths = shift_mask.sum(dim=1).clamp(min=1.0)
    return seq_logps, lengths

def load_sft_peft_model(model_name: str, adapter_path: str, trainable: bool = True):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
    return model

@torch.no_grad()
def precompute_ref_logps(model, dataset, pad_id: int, batch_size: int = 4):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_pref(b, pad_id))
    idx = 0
    for batch in loader:
        c_ids, c_attn, c_comp = batch["chosen_ids"].cuda(), batch["chosen_attn"].cuda(), batch["chosen_comp"].cuda()
        r_ids, r_attn, r_comp = batch["rejected_ids"].cuda(), batch["rejected_attn"].cuda(), batch["rejected_comp"].cuda()
        ref_c, _ = get_seq_logps(model, c_ids, c_attn, c_comp)
        ref_r, _ = get_seq_logps(model, r_ids, r_attn, r_comp)
        for rc, rr in zip(ref_c.cpu().tolist(), ref_r.cpu().tolist()):
            dataset.items[idx]["ref_c_logp"] = rc
            dataset.items[idx]["ref_r_logp"] = rr
            idx += 1

def train_and_eval_method(method: str, cfg: dict, dataset: PreferenceDataset, tokenizer, test_ds):
    print(f"\n==================== Training {method.upper()} ====================")
    torch.cuda.reset_peak_memory_stats()
    model = load_sft_peft_model(cfg["model_name"], "checkpoints/sft_adapter", trainable=True)
    model.train()

    bs = cfg["preference"]["batch_size"]
    accum = cfg["preference"]["grad_accum"]
    epochs = cfg["preference"]["epochs"]
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, collate_fn=lambda b: collate_pref(b, tokenizer.pad_token_id))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["preference"]["lr"], weight_decay=0.01)
    total_steps = math.ceil(len(loader) / accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)

    t0 = time.time()
    step = 0
    loss_hist, acc_hist = [], []

    for ep in range(epochs):
        optimizer.zero_grad()
        for b_idx, batch in enumerate(loader):
            c_ids, c_attn, c_comp = batch["chosen_ids"].cuda(), batch["chosen_attn"].cuda(), batch["chosen_comp"].cuda()
            r_ids, r_attn, r_comp = batch["rejected_ids"].cuda(), batch["rejected_attn"].cuda(), batch["rejected_comp"].cuda()

            with torch.amp.autocast("cuda"):
                pi_c, len_c = get_seq_logps(model, c_ids, c_attn, c_comp)
                pi_r, len_r = get_seq_logps(model, r_ids, r_attn, r_comp)

                if method == "dpo":
                    beta = cfg["preference"]["dpo_beta"]
                    ref_c = batch["ref_c_logp"].cuda()
                    ref_r = batch["ref_r_logp"].cuda()
                    logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
                elif method == "simpo":
                    beta = cfg["preference"]["simpo_beta"]
                    gamma = cfg["preference"]["simpo_gamma"]
                    logits = beta * ((pi_c / len_c) - (pi_r / len_r)) - gamma

                loss = -F.logsigmoid(logits).mean() / accum

            loss.backward()
            loss_hist.append(float(loss.item() * accum))
            acc_hist.append(float((logits > 0).float().mean().item()))

            if (b_idx + 1) % accum == 0 or (b_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 10 == 0 or step == total_steps:
                    print(f"  [{method.upper()}] Step {step}/{total_steps} | Loss: {sum(loss_hist[-10:])/len(loss_hist[-10:]):.4f} | Reward Acc: {sum(acc_hist[-10:])/len(acc_hist[-10:]):.2%}")

    train_min = round((time.time() - t0) / 60.0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    save_dir = f"checkpoints/{method}_adapter"
    model.save_pretrained(save_dir)
    print(f"Saved {method.upper()} adapter to {save_dir} ({train_min} min, Peak VRAM: {peak_vram} GB)")

    print(f"=== Evaluating {method.upper()} on GSM8K Test Set ===")
    metrics = evaluate_gsm8k(
        model, tokenizer, test_ds,
        max_new_tokens=cfg["eval"]["max_new_tokens"],
        batch_size=cfg["eval"]["batch_size"],
        save_path=f"results/phase2_{method}_preds.jsonl",
    )
    metrics["train_time_min"] = train_min
    metrics["peak_vram_gb"] = peak_vram
    metrics["final_pref_loss"] = round(sum(loss_hist[-10:]) / len(loss_hist[-10:]), 4)
    metrics["final_reward_acc_pct"] = round((sum(acc_hist[-10:]) / len(acc_hist[-10:])) * 100.0, 2)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return metrics

def main():
    with open("configs/experiment.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    _, test_ds = load_gsm8k_splits(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    pref_ds = PreferenceDataset("results/preference_pairs.jsonl", tokenizer, max_len=cfg["preference"]["max_seq_len"])
    print(f"Loaded {len(pref_ds)} clean preference pairs.")

    print("Precomputing reference SFT log-probabilities for DPO...")
    ref_model = load_sft_peft_model(cfg["model_name"], "checkpoints/sft_adapter", trainable=False)
    precompute_ref_logps(ref_model, pref_ds, tokenizer.pad_token_id)
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    dpo_metrics = train_and_eval_method("dpo", cfg, pref_ds, tokenizer, test_ds)
    simpo_metrics = train_and_eval_method("simpo", cfg, pref_ds, tokenizer, test_ds)

    with open("results/phase1_summary.json") as f:
        p1 = json.load(f)

    summary = {
        "base": p1["base"],
        "sft": p1["sft"],
        "dpo": dpo_metrics,
        "simpo": simpo_metrics,
    }
    with open("results/phase2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Phase 2 Complete! Summary ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
