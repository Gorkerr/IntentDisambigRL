"""
统计 SFT 数据集经 chat_template 编码后的 token 长度分布
"""

import json
from pathlib import Path
from transformers import AutoTokenizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_PATH = "/root/models/Qwen3-8B"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    lengths = []
    for split in ["sft_train.jsonl", "sft_val.jsonl"]:
        path = DATA_DIR / split
        if not path.exists():
            continue
        with open(path, "r") as f:
            for line in f:
                sample = json.loads(line)
                messages = sample["messages"]
                enable_thinking = sample.get("enable_thinking", True)
                ids = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=False, tokenize=True,
                    enable_thinking=enable_thinking, return_dict=False
                )
                lengths.append(len(ids))

    lengths.sort()
    n = len(lengths)
    print(f"Total samples: {n}")
    print(f"Min:    {lengths[0]}")
    print(f"P25:    {lengths[n//4]}")
    print(f"P50:    {lengths[n//2]}")
    print(f"P75:    {lengths[3*n//4]}")
    print(f"P90:    {lengths[int(n*0.9)]}")
    print(f"P95:    {lengths[int(n*0.95)]}")
    print(f"P99:    {lengths[int(n*0.99)]}")
    print(f"Max:    {lengths[-1]}")
    print(f"\nSuggested max_length (cover P95): {lengths[int(n*0.95)]}")
    print(f"Suggested max_length (cover P99): {lengths[int(n*0.99)]}")


if __name__ == "__main__":
    main()
