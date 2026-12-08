import os
import json
import time
import math
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

class VerifierDataset(Dataset):
    def __init__(self, pairs: list, tokenizer, max_len: int = 512):
        self.samples = []
        for row in pairs:
            for text, label in [(row["chosen"], 1.0), (row["rejected"], 0.0)]:
                full_text = row["prompt"] + text
                ids = tokenizer(full_text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
                self.samples.append({"input_ids": ids, "label": label})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_verifier(batch, pad_id: int):
    max_l = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for x in batch:
        pad_len = max_l - len(x["input_ids"])
        input_ids.append([pad_id] * pad_len + x["input_ids"])
        attn_mask.append([0] * pad_len + [1] * len(x["input_ids"]))
        labels.append(x["label"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.float32),
    }

@torch.no_grad()
def evaluate_verifier(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        with torch.amp.autocast("cuda"):
            logits = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
        probs = torch.sigmoid(logits.float()).cpu().tolist()
        all_probs.extend(probs)
        all_labels.extend(batch["labels"].tolist())

    preds = [1.0 if p >= 0.5 else 0.0 for p in all_probs]
    acc = sum(int(p == y) for p, y in zip(preds, all_labels)) / len(all_labels)
    auc = roc_auc_score(all_labels, all_probs)
    return round(acc * 100.0, 2), round(auc * 100.0, 2)

def main():
    with open("configs/experiment.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    all_pairs = [json.loads(line) for line in open("results/preference_pairs.jsonl")]

    split_idx = int(len(all_pairs) * 0.85)
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = VerifierDataset(train_pairs, tokenizer, max_len=cfg["verifier"]["max_seq_len"])
    val_ds = VerifierDataset(val_pairs, tokenizer, max_len=cfg["verifier"]["max_seq_len"])
    print(f"Verifier Dataset -> Train traces: {len(train_ds)} | Val traces: {len(val_ds)}")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"],
        num_labels=1,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=cfg["verifier"]["lora_r"],
        lora_alpha=cfg["verifier"]["lora_alpha"],
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    bs = cfg["verifier"]["batch_size"]
    accum = cfg["verifier"]["grad_accum"]
    epochs = cfg["verifier"]["epochs"]

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=lambda b: collate_verifier(b, tokenizer.pad_token_id))
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, collate_fn=lambda b: collate_verifier(b, tokenizer.pad_token_id))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["verifier"]["lr"], weight_decay=0.01)
    total_steps = math.ceil(len(train_loader) / accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=5, num_training_steps=total_steps)

    print("\n=== Training Outcome Verifier (Reward Model) ===")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        ep_loss = 0.0
        for b_idx, batch in enumerate(train_loader):
            ids = batch["input_ids"].cuda()
            mask = batch["attention_mask"].cuda()
            labels = batch["labels"].cuda()
            with torch.amp.autocast("cuda"):
                logits = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, labels) / accum
            loss.backward()
            ep_loss += float(loss.item() * accum)

            if (b_idx + 1) % accum == 0 or (b_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_acc, val_auc = evaluate_verifier(model, val_loader)
        print(f"  Epoch {ep}/{epochs} | Train BCE Loss: {ep_loss/len(train_loader):.4f} | Val Acc: {val_acc}% | Val AUROC: {val_auc}%")

    train_min = round((time.time() - t0) / 60.0, 2)
    save_dir = "checkpoints/verifier_adapter"
    model.save_pretrained(save_dir)

    metrics = {
        "train_traces": len(train_ds),
        "val_traces": len(val_ds),
        "val_accuracy_pct": val_acc,
        "val_auroc_pct": val_auc,
        "train_time_min": train_min,
    }
    with open("results/phase3_verifier_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nVerifier saved to {save_dir}:", metrics)

if __name__ == "__main__":
    main()
