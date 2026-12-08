import re
from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a precise mathematical reasoning assistant. "
    "Solve the problem step by step, and put your final numerical answer after '#### '."
)

def extract_gold_answer(answer_text: str) -> str:
    match = re.search(r"####\s*(-?[\d,\.]+)", answer_text)
    if match:
        return match.group(1).replace(",", "").strip()
    return ""

def extract_pred_answer(pred_text: str) -> str:
    match = re.search(r"####\s*(-?[\d,\.]+)", pred_text)
    if match:
        return match.group(1).replace(",", "").strip()
    # Fallback: last number in response
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", pred_text)
    return nums[-1].replace(",", "").strip() if nums else ""

def load_gsm8k_splits(cfg: dict):
    ds = load_dataset(cfg["data"]["dataset_name"], cfg["data"]["dataset_config"])
    train_ds = ds["train"].shuffle(seed=cfg["seed"]).select(range(cfg["data"]["sft_train_size"]))
    test_ds = ds["test"].select(range(cfg["data"]["eval_test_size"]))
    return train_ds, test_ds

def format_chat_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
