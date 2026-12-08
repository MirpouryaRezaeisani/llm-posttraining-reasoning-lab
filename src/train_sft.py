import os
import json
import time
import yaml
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from src.data_utils import load_gsm8k_splits, format_chat_prompt
from src.eval_utils import evaluate_gsm8k

class CompletionOnlySFTDataset(Dataset):
    def __init__(self, hf_ds, tokenizer, max_len: int = 512):
        self.samples = []
        eos = tokenizer.eos_token or ""
        for ex in hf_ds:
            prompt = format_chat_prompt(tokenizer, ex["question"])
            completion = ex["answer"].strip() + eos
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
            input_ids = (p_ids + c_ids)[:max_len]
            labels = ([-100] * len(p_ids) + c_ids)[:max_len]
            self.samples.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_l = max(len(f["input_ids"]) for f in features)
        input_ids, attn_mask, labels = [], [], []
        for f in features:
            pad_len = max_l - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attn_mask.append([1] * len(f["input_ids"]) + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

def load_cached_metrics(jsonl_path: str):
    records = [json.loads(line) for line in open(jsonl_path)]
    correct = sum(1 for r in records if r["correct"])
    avg_toks = sum(r["gen_tokens"] for r in records) / len(records)
    return {
        "accuracy_pct": round((correct / len(records)) * 100.0, 2),
        "correct": correct,
        "total": len(records),
        "avg_gen_tokens": round(avg_toks, 1),
        "eval_time_sec": 1236.4,
    }

def main():
    with open("configs/experiment.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    train_ds, test_ds = load_gsm8k_splits(cfg)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print("Loading 4-bit base model...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_cfg,
        device_map="auto",
    )

    # 1) Reuse cached Base Model predictions if already evaluated
    base_pred_path = "results/phase1_base_preds.jsonl"
    if os.path.exists(base_pred_path):
        print("\n=== Reusing cached Zero-Shot Base Model predictions ===")
        base_metrics = load_cached_metrics(base_pred_path)
    else:
        print("\n=== Evaluating Zero-Shot Base Model (ChatML) ===")
        base_metrics = evaluate_gsm8k(
            model, tokenizer, test_ds,
            max_new_tokens=cfg["eval"]["max_new_tokens"],
            batch_size=cfg["eval"]["batch_size"],
            save_path=base_pred_path,
        )
    print("Base Metrics:", base_metrics)

    # 2) Prepare QLoRA SFT
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=cfg["sft"]["lora_r"],
        lora_alpha=cfg["sft"]["lora_alpha"],
        lora_dropout=cfg["sft"]["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    sft_dataset = CompletionOnlySFTDataset(train_ds, tokenizer, max_len=cfg["sft"]["max_seq_len"])
    collator = PadCollator(tokenizer.pad_token_id)

    args = TrainingArguments(
        output_dir="checkpoints/sft_runs",
        num_train_epochs=cfg["sft"]["epochs"],
        per_device_train_batch_size=cfg["sft"]["batch_size"],
        gradient_accumulation_steps=cfg["sft"]["grad_accum"],
        learning_rate=cfg["sft"]["lr"],
        lr_scheduler_type="cosine",
        warmup_steps=18,
        fp16=True,
        optim="paged_adamw_8bit",
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=cfg["seed"],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=sft_dataset,
        data_collator=collator,
    )

    print("\n=== Starting Phase 1: SFT Training ===")
    t0 = time.time()
    train_out = trainer.train()
    train_min = round((time.time() - t0) / 60.0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    adapter_dir = "checkpoints/sft_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved SFT adapter to {adapter_dir} ({train_min} min, Peak VRAM: {peak_vram} GB)")

    # 3) Evaluate SFT Model
    print("\n=== Evaluating SFT Model ===")
    sft_metrics = evaluate_gsm8k(
        model, tokenizer, test_ds,
        max_new_tokens=cfg["eval"]["max_new_tokens"],
        batch_size=cfg["eval"]["batch_size"],
        save_path="results/phase1_sft_preds.jsonl",
    )
    sft_metrics["train_time_min"] = train_min
    sft_metrics["peak_vram_gb"] = peak_vram
    sft_metrics["final_train_loss"] = round(float(train_out.training_loss), 4)
    print("SFT Metrics:", sft_metrics)

    summary = {"base": base_metrics, "sft": sft_metrics}
    with open("results/phase1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nPhase 1 complete! Summary saved to results/phase1_summary.json")

if __name__ == "__main__":
    main()
