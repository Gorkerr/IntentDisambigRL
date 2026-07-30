"""
使用 DeepSeek-V4-Pro 抓取 SFT 消歧轨迹数据。
读取 sft.jsonl，并发调用 API，结果保存为 sft_traces.jsonl
使用前记得替换 api key
"""
# 共7000条样本，利用deepseek-v4-pro抓取轨迹，生成sft_traces.jsonl

# sft.jsonl -> sft_traces.jsonl

import os
import json
import argparse
import concurrent.futures
from concurrent.futures import as_completed
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

#multipleQA: <detect> -> <interpret> -> <assess> -> <clarify>
#singleQA: <detect> -> <answer>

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

client = None

# 初始化一个deepseekv4-pro客户端
def init_client():
    global client
    client = OpenAI(
        api_key="sk-e119e86ffc0d4e039e2905e871d45945",
        base_url="https://api.deepseek.com",
        timeout=300.0,  # 5分钟，thinking模式推理耗时长
    )


def call_api(question):
    """调用 DeepSeek-V4-Pro 生成消歧轨迹"""
    if client is None:
        init_client()

    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        stream=False,
        temperature=0.7,
        max_tokens=8192,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}}
    )
    return response.choices[0].message.reasoning_content.strip(), response.choices[0].message.content.strip()


def process_sample(sample):
    """处理单条样本，返回带轨迹的结果"""
    question = sample["question"]
    try:
        reasoning_content, trace = call_api(question)
        return {
            "id": sample["id"],
            "question": question,
            # annotations为人工标注的可解释空间
            "annotations": sample["annotations"],
            # nq_answer是groud truth
            "nq_answer": sample["nq_answer"],
            # 模型的推理过程
            "reasoning_content": reasoning_content,
            # 模型的最终回答，遵循path A或者path B的格式
            "response": trace,
            "success": True
        }
    except Exception as e:
        return {
            "id": sample["id"],
            "question": question,
            "annotations": sample["annotations"],
            "response": None,
            "success": False,
            "error": str(e)
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DATA_DIR / "sft.jsonl"))
    parser.add_argument("--output", default=str(DATA_DIR / "sft_traces.jsonl"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    init_client()

    # 加载数据
    with open(args.input, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]

    # 支持断点续传：跳过已完成的
    done_ids = set()
    output_path = Path(args.output)
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record.get("success"):
                    done_ids.add(record["id"])
        print(f"Resuming: {len(done_ids)} already completed, skipping.")

    todo = [s for s in samples if s["id"] not in done_ids]

    # # 先测试2个
    # todo = todo[:2]
    print(f"Total: {len(samples)}, Todo: {len(todo)}, Workers: {args.workers}")
    # 并发抓取
    success, fail = 0, 0
    with open(args.output, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_sample, s): s for s in todo}
            for future in tqdm(as_completed(futures), total=len(todo), desc="Generating"):
                result = future.result()
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                if result["success"]:
                    success += 1
                else:
                    fail += 1

    print(f"\nDone. Success: {success}, Failed: {fail}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
