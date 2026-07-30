"""
筛选 sft_traces.jsonl 中的高质量轨迹，输出 sft_traces_filtered.jsonl
"""

# 对7000条SFT-trace样本进行过滤，留下4453条高质量样本
# 过滤后的sft-trace样本中singleAnswer占比70%
# 然后对singleAnswer进行下采样，提高multipleQA的占比

import json
import re
import argparse
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def extract_section(text, tag):
    """提取<tag>...</tag>之间的内容"""
    # r表示保持原有字符串，f表示字符串
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    # match.group(0)是原始字符串
    return match.group(1).strip() if match else None


def get_type(sample):
    anno_type = sample["annotations"]["type"]
    if isinstance(anno_type, list):
        return anno_type[0]
    return anno_type


def get_gold_interpretations(sample):
    """从annotations中提取gold消歧解读"""
    qa_pairs = sample["annotations"].get("qaPairs", [])
    if not qa_pairs:
        return []
    # qaPairs可能是列表中的第一个元素
    pair = qa_pairs[0] if qa_pairs else {}
    questions = pair.get("question", [])
    if isinstance(questions, list):
        return questions
    return []

# 根据sample_type判断response是否符合预期的路径A或路径B格式

def check_format(response, sample_type):
    """检查格式完备性，返回 (pass, reason)"""
    if not response:
        return False, "empty_response"

    if sample_type == "multipleQAs":
        # Path A: 必须有 detect, interpret, assess, clarify
        required = ["detect", "interpret", "assess", "clarify"]
        for tag in required:
            if f"<{tag}>" not in response or f"</{tag}>" not in response:
                return False, f"missing_tag_{tag}"
        # 检查标签顺序
        positions = [response.index(f"<{tag}>") for tag in required]
        if positions != sorted(positions):
            return False, "wrong_tag_order"

    else:
        # Path B: 必须有 detect + answer，detect中含NO_AMBIGUITY
        if "<detect>" not in response or "</detect>" not in response:
            return False, "missing_detect"
        detect_content = extract_section(response, "detect")
        if "NO_AMBIGUITY" not in detect_content:
            return False, "missing_no_ambiguity"
        if "<answer>" not in response or "</answer>" not in response:
            return False, "missing_answer"

    return True, "ok"


def check_path_consistency(response, sample_type):
    """检查路径一致性：multipleQAs不该走Path B，singleAnswer不该走Path A"""
    detect_content = extract_section(response, "detect")
    if not detect_content:
        return False, "no_detect_content"

    has_no_ambiguity = "NO_AMBIGUITY" in detect_content
    has_clarify = "<clarify>" in response

    if sample_type == "multipleQAs":
        if has_no_ambiguity:
            return False, "ambiguous_sample_marked_unambiguous"
    else:
        if has_clarify and not has_no_ambiguity:
            return False, "unambiguous_sample_marked_ambiguous"

    return True, "ok"


def check_interpret_json(response):
    """检查interpret中的JSON是否合法，返回解析后的列表"""
    content = extract_section(response, "interpret")
    if not content:
        return None, "no_interpret_content"

    # 尝试提取JSON数组（可能被包裹在```json...```中）
    json_match = re.search(r'\[.*\]', content, re.DOTALL)
    if not json_match:
        return None, "no_json_array"

    try:
        parsed = json.loads(json_match.group())
        if not isinstance(parsed, list) or len(parsed) < 2:
            return None, "less_than_2_interpretations"
        # 每个元素必须有interpretation字段
        for item in parsed:
            if "interpretation" not in item:
                return None, "missing_interpretation_field"
        return parsed, "ok"
    except json.JSONDecodeError:
        return None, "json_parse_error"


def check_assess_json(response):
    """检查assess中的概率分布"""
    content = extract_section(response, "assess")
    if not content:
        return False, "no_assess_content"

    json_match = re.search(r'\[.*\]', content, re.DOTALL)
    if not json_match:
        return False, "no_json_array"

    try:
        parsed = json.loads(json_match.group())
        if not isinstance(parsed, list) or len(parsed) < 2:
            return False, "less_than_2_items"
        # 检查概率之和
        probs = [item.get("probability", 0) for item in parsed]
        total = sum(probs)
        if not (0.9 <= total <= 1.1):
            return False, f"prob_sum_{total:.2f}"
        # 不能退化（全给一个）
        if max(probs) > 0.95:
            return False, "degenerate_distribution"
        return True, "ok"
    except (json.JSONDecodeError, TypeError):
        return False, "json_parse_error"


def check_clarify(response):
    """检查澄清问题的简洁性"""
    content = extract_section(response, "clarify")
    if not content:
        return False, "no_clarify_content"
    word_count = len(content.split())
    if word_count > 35:
        return False, f"too_long_{word_count}_words"
    if "?" not in content:
        return False, "no_question_mark"
    return True, "ok"


def filter_traces():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DATA_DIR / "sft_traces.jsonl"))
    parser.add_argument("--output", default=str(DATA_DIR / "sft_traces_filtered.jsonl"))
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        traces = [json.loads(line) for line in f]

    # 统计
    stats = {"total": len(traces), "pass": 0, "fail_reasons": {}}
    filtered = []

    for sample in tqdm(traces, desc="Filtering"):
        if not sample.get("success") or not sample.get("response"):
            stats["fail_reasons"]["api_failed"] = stats["fail_reasons"].get("api_failed", 0) + 1
            continue

        response = sample["response"]
        sample_type = get_type(sample)

        # 1. 格式检查
        ok, reason = check_format(response, sample_type)
        if not ok:
            stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
            continue

        # 2. 路径一致性
        ok, reason = check_path_consistency(response, sample_type)
        if not ok:
            stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
            continue

        # 以下仅对 multipleQAs 检查
        if sample_type == "multipleQAs":
            # 3. interpret JSON合法性
            interpretations, reason = check_interpret_json(response)
            if interpretations is None:
                stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
                continue

            # 4. assess概率合理性
            ok, reason = check_assess_json(response)
            if not ok:
                stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
                continue

            # 5. clarify简洁性
            ok, reason = check_clarify(response)
            if not ok:
                stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
                continue

        # 对singleAnswer样本，用官方答案替换模型生成的answer
        if sample_type == "singleAnswer":
            nq_answer = sample.get("nq_answer", "")
            if isinstance(nq_answer, list):
                nq_answer = nq_answer[0] if nq_answer else ""
            if nq_answer:
                response = re.sub(
                    r"<answer>.*?</answer>",
                    f"<answer>\n{nq_answer}\n</answer>",
                    response, flags=re.DOTALL
                )
                sample["response"] = response

        stats["pass"] += 1
        filtered.append(sample)

    # 保存
    with open(args.output, "w", encoding="utf-8") as f:
        for item in filtered:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 打印统计
    print(f"\n{'='*50}")
    print(f"Filter Results:")
    print(f"  Total:  {stats['total']}")
    print(f"  Passed: {stats['pass']} ({stats['pass']*100//max(stats['total'],1)}%)")
    print(f"  Failed: {stats['total'] - stats['pass']}")
    print(f"\nFail reasons:")
    for reason, count in sorted(stats["fail_reasons"].items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    print(f"\nOutput: {args.output}")


if __name__ == "__main__":
    filter_traces()
