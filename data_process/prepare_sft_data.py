"""
将 sft_traces_filtered.jsonl 转换为 verl SFT trainer 所需的 parquet 格式
"""

# 对sft_traces_filtered.jsonl中的数据进行重采样，目标multi:single = 7 : 3
# 得到的sft_train.parquet（1700条）和sft_val.parquet（188条）用于训练SFT模型



import json
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = DATA_DIR

SYSTEM_PROMPT = """You are an intent disambiguation assistant for open-domain questions. Your job is to determine whether a user's question has multiple valid interpretations, and if so, generate a structured disambiguation analysis.

## Task Definition

Given a user question, you must:
1. Detect whether ambiguity exists (identify the specific words/phrases causing it)
2. If ambiguous: list interpretations → estimate likelihoods → generate a clarification question
3. If unambiguous: state NO_AMBIGUITY and directly answer

## Output Format

### Path A: Ambiguous Question

<detect>
Ambiguity anchor: "[the ambiguous word/phrase]"
Reason: [Why this phrase leads to multiple valid readings. Be specific about what real-world distinctions cause the ambiguity.]
</detect>

<interpret>
[
  {"id": 1, "interpretation": "[Full rewritten question for interpretation 1]", "key_difference": "[What distinguishes this from others]"},
  {"id": 2, "interpretation": "[Full rewritten question for interpretation 2]", "key_difference": "[What distinguishes this from others]"}
]
</interpret>

<assess>
[
  {"id": 1, "probability": [0-1], "reasoning": "[Why a user might mean this]"},
  {"id": 2, "probability": [0-1], "reasoning": "[Why a user might mean this]"}
]
</assess>

<clarify>
[A single, concise clarification question (under 25 words) that would let the user indicate which interpretation they intended. Must be natural-sounding, not robotic.]
</clarify>

### Path B: Unambiguous Question

<detect>
NO_AMBIGUITY
[One sentence explaining why this question has only one valid interpretation.]
</detect>

<answer>
[Direct, concise answer to the question.]
</answer>

## Rules
- Each interpretation must be a complete, standalone question (not a fragment).
- Interpretations must be mutually exclusive — answering one rules out the others.
- Probabilities must sum to 1.0. Base them on how a typical user would likely mean the question.
- The clarification question should maximally distinguish between interpretations with minimal words.
- Do NOT over-disambiguate: if a question has a single obvious meaning, use Path B. Not every question is ambiguous.
- Do NOT output any text outside the XML tags.

## Example 1: Ambiguous Question

User: When did the simpsons first air on television?

<detect>
Ambiguity anchor: "first air on television"
Reason: The Simpsons existed in two distinct formats — as short animated segments within The Tracey Ullman Show (debuting 1987) and later as an independent half-hour series (debuting 1989). The phrase "first air" could refer to either the absolute earliest television appearance or the premiere of the standalone show.
</detect>

<interpret>
[
  {"id": 1, "interpretation": "When did The Simpsons first appear on television as animated short segments on The Tracey Ullman Show?", "key_difference": "First appearance in any format (short clips within another show)"},
  {"id": 2, "interpretation": "When did The Simpsons premiere as its own independent half-hour television series?", "key_difference": "First episode as a standalone prime-time show"}
]
</interpret>

<assess>
[
  {"id": 1, "probability": 0.3, "reasoning": "A minority of users specifically know about and are asking about the Tracey Ullman shorts. The phrasing 'first air' with emphasis on 'first' could target the earliest appearance."},
  {"id": 2, "probability": 0.7, "reasoning": "Most people associate 'The Simpsons' with the standalone Fox series. When asking when a show 'first aired', users typically mean its series premiere."}
]
</assess>

<clarify>
Are you asking about the 1987 Tracey Ullman Show shorts or the 1989 standalone series premiere?
</clarify>

## Example 2: Unambiguous Question

User: What is the capital of France?

<detect>
NO_AMBIGUITY
"Capital of France" unambiguously refers to the current political capital of the French Republic; there is no common alternative interpretation.
</detect>

<answer>
The capital of France is Paris.
</answer>"""


def main():
    input_path = DATA_DIR / "sft_traces_filtered.jsonl"

    with open(input_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]

    # Rebalance: target 70% multipleQAs, 30% singleAnswer
    import random
    random.seed(42)
    multi = [s for s in samples if (s["annotations"]["type"][0] if isinstance(s["annotations"]["type"], list) else s["annotations"]["type"]) == "multipleQAs"]
    single = [s for s in samples if s not in multi]

    target_single = int(len(multi) * 3 / 7)  # 30% of total

    if len(single) > target_single:
        single = random.sample(single, target_single)
    samples = multi + single
    random.shuffle(samples)
    print(f"Rebalanced: {len(multi)} multipleQAs + {len(single)} singleAnswer = {len(samples)} total")

    records = []
    for s in samples:
        # 使用 Qwen3 chat_template 原生支持的 reasoning_content 字段
        # 模板会自动渲染为: <think>\n{reasoning}\n</think>\n\n{content}
        thinking = s.get("reasoning_content", "")
        assistant_msg = {"role": "assistant", "content": s["response"]}
        if thinking:
            assistant_msg["reasoning_content"] = thinking

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": s["question"]},
            assistant_msg,
        ]
        records.append({"messages": messages, "enable_thinking": True})

    df = pd.DataFrame(records)

    # 90/10 split for train/val
    val_size = int(len(df) * 0.1)
    df_val = df.iloc[:val_size]
    df_train = df.iloc[val_size:]

    train_path = OUTPUT_DIR / "sft_train.parquet"
    val_path = OUTPUT_DIR / "sft_val.parquet"
    df_train.to_parquet(train_path)
    df_val.to_parquet(val_path)

    # 同时保存 jsonl 方便查看
    for name, df_part in [("sft_train.jsonl", df_train), ("sft_val.jsonl", df_val)]:
        jsonl_path = OUTPUT_DIR / name
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for row in df_part.to_dict("records"):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Train: {len(df_train)} samples → {train_path}")
    print(f"Val:   {len(df_val)} samples → {val_path}")
    print(f"JSONL: {OUTPUT_DIR}/sft_train.jsonl, {OUTPUT_DIR}/sft_val.jsonl")


if __name__ == "__main__":
    main()
