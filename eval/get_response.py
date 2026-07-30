"""
获取模型对测试集的response。支持 base模型（Qwen3-8B）和 SFT/RL 模型。
"""
import argparse
import json
import os
import concurrent.futures
from pathlib import Path
from tqdm import tqdm
import openai
import time

from prompts import system_prompt

EVAL_DIR = Path(__file__).resolve().parent


def request_model(base_url, model_name, messages, temperature=0.7, max_tokens=4096):
    client = openai.Client(base_url=f"http://{base_url}/v1", api_key="EMPTY")
    for _ in range(5):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            # Qwen3 带 <think> 标签，取 think 后面的内容
            if "</think>" in content:
                return content.split("</think>")[-1].strip()
            return content.strip()
        except Exception as e:
            continue
    return ""


def process_sample(sample, args):
    question = sample["question"]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    response = request_model(args.base_url, args.model_name, messages)
    return response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_url", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="test_data.jsonl")
    parser.add_argument("--concurrent", type=int, default=128)
    args = parser.parse_args()

    # 加载数据
    dataset_path = EVAL_DIR / "dataset" / args.dataset
    with open(dataset_path, "r") as f:
        samples = [json.loads(line) for line in f]

    # 输出路径
    output_dir = EVAL_DIR / "output"
    output_dir.mkdir(exist_ok=True)
    model_basename = Path(args.model_name).name
    output_path = output_dir / f"{model_basename}.{args.dataset}"

    # 断点续传
    done_ids = set()
    if output_path.exists():
        with open(output_path, "r") as f:
            for line in f:
                d = json.loads(line)
                if d.get("response", ""):
                    done_ids.add(d.get("id"))
        print(f"Resuming: {len(done_ids)} already done.")

    todo = [s for s in samples if s.get("id") not in done_ids]
    print(f"Total: {len(samples)}, Todo: {len(todo)}, Concurrent: {args.concurrent}")

    # 测试请求
    # response = request_model(args.base_url, args.model_name, "你是谁")
    # print(f"Test Request:\n{response}")

    with open(output_path, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrent) as executor:
            futures = {executor.submit(process_sample, s, args): s for s in todo}
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(todo), desc="Inference"):
                sample = futures[future]
                response = future.result()
                sample["response"] = response
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                fout.flush()

    print(f"Done. Output: {output_path}")


if __name__ == "__main__":
    main()
