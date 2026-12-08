import json
import time
import torch
from tqdm import tqdm
from src.data_utils import format_chat_prompt, extract_gold_answer, extract_pred_answer

@torch.no_grad()
def evaluate_gsm8k(model, tokenizer, test_ds, max_new_tokens: int = 512, batch_size: int = 8, save_path: str = None):
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = []
    correct = 0
    total_gen_tokens = 0
    t0 = time.time()

    questions = [ex["question"] for ex in test_ds]
    golds = [extract_gold_answer(ex["answer"]) for ex in test_ds]

    for i in tqdm(range(0, len(questions), batch_size), desc="Evaluating"):
        batch_q = questions[i : i + batch_size]
        batch_g = golds[i : i + batch_size]
        prompts = [format_chat_prompt(tokenizer, q) for q in batch_q]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

        for j, out_ids in enumerate(outputs):
            gen_ids = out_ids[prompt_len:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            pred_num = extract_pred_answer(gen_text)
            is_correct = (pred_num == batch_g[j]) and (batch_g[j] != "")
            if is_correct:
                correct += 1
            n_toks = int((gen_ids != tokenizer.pad_token_id).sum().item())
            total_gen_tokens += n_toks

            records.append({
                "idx": i + j,
                "question": batch_q[j],
                "gold": batch_g[j],
                "pred": pred_num,
                "correct": is_correct,
                "gen_tokens": n_toks,
                "response": gen_text,
            })

    elapsed = time.time() - t0
    acc = (correct / len(questions)) * 100.0
    avg_tokens = total_gen_tokens / len(questions)

    if save_path:
        with open(save_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    return {
        "accuracy_pct": round(acc, 2),
        "correct": correct,
        "total": len(questions),
        "avg_gen_tokens": round(avg_tokens, 1),
        "eval_time_sec": round(elapsed, 1),
    }
