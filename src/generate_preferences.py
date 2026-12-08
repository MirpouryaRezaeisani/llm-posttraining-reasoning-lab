import os
import json
import yaml
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from src.data_utils import format_chat_prompt, extract_gold_answer, extract_pred_answer

@torch.no_grad()
def main():
    with open("configs/experiment.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    ds = load_dataset(cfg["data"]["dataset_name"], cfg["data"]["dataset_config"])
    start_idx = cfg["data"]["sft_train_size"]
    end_idx = start_idx + cfg["data"]["pref_pool_size"]
    pref_pool = ds["train"].shuffle(seed=cfg["seed"]).select(range(start_idx, end_idx))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print("Loading SFT model for On-Policy Preference Generation...")
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, "checkpoints/sft_adapter")
    model.eval()

    k = cfg["preference"]["num_samples_per_prompt"]
    bs = cfg["preference"]["gen_batch_size"]
    pairs = []
    chosen_lens, rejected_lens = [], []

    for i in tqdm(range(0, len(pref_pool), bs), desc="Sampling Preference Pairs"):
        batch = pref_pool.select(range(i, min(i + bs, len(pref_pool))))
        prompts = [format_chat_prompt(tokenizer, ex["question"]) for ex in batch]
        golds = [extract_gold_answer(ex["answer"]) for ex in batch]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg["preference"]["sample_max_tokens"],
            do_sample=True,
            temperature=cfg["preference"]["sample_temp"],
            top_p=0.95,
            num_return_sequences=k,
            pad_token_id=tokenizer.pad_token_id,
        )

        for idx_in_batch in range(len(batch)):
            cand_outputs = outputs[idx_in_batch * k : (idx_in_batch + 1) * k]
            correct_resps, wrong_resps = [], []
            for out_ids in cand_outputs:
                gen_text = tokenizer.decode(out_ids[prompt_len:], skip_special_tokens=True).strip()
                pred = extract_pred_answer(gen_text)
                if pred == golds[idx_in_batch] and golds[idx_in_batch] != "":
                    correct_resps.append(gen_text)
                else:
                    wrong_resps.append(gen_text)

            if correct_resps and wrong_resps:
                chosen = correct_resps[0]
                rejected = wrong_resps[0]
                chosen_lens.append(len(tokenizer.encode(chosen)))
                rejected_lens.append(len(tokenizer.encode(rejected)))
                pairs.append({
                    "prompt": prompts[idx_in_batch],
                    "question": batch[idx_in_batch]["question"],
                    "gold": golds[idx_in_batch],
                    "chosen": chosen,
                    "rejected": rejected,
                })

    out_path = "results/preference_pairs.jsonl"
    with open(out_path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    stats = {
        "pool_size": len(pref_pool),
        "valid_pairs": len(pairs),
        "avg_chosen_tokens": round(sum(chosen_lens) / max(len(chosen_lens), 1), 1),
        "avg_rejected_tokens": round(sum(rejected_lens) / max(len(rejected_lens), 1), 1),
    }
    with open("results/preference_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("\nPreference Generation Complete:", stats)

if __name__ == "__main__":
    main()
