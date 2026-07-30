"""
IntentDisambigRL 评测脚本
"""
import argparse
import json
import re
import time
import concurrent.futures
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import numpy as np
import openai

from prompts import JUDGE_COVERAGE_PROMPT, JUDGE_UTILITY_PROMPT

EVAL_DIR = Path(__file__).resolve().parent

# Weights — same as intent_disambig.py
W_FORMAT = 0.2
W_INTERPRET = 0.40
W_UTILITY = 0.40


# ============ Judge Client ============
def request_judge(base_url, model_name, prompt, max_tokens=64):
    client = openai.Client(base_url=f"http://{base_url}/v1", api_key="EMPTY")
    for _ in range(3):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            time.sleep(1)
    return ""


# ============ Utils ============
def extract_section(text, tag):
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def get_type(sample):
    t = sample["annotations"]["type"]
    return t[0] if isinstance(t, list) else t


def get_gold_interpretations(sample):
    qa_pairs = sample["annotations"].get("qaPairs", [])
    if not qa_pairs:
        return []
    questions = qa_pairs[0].get("question", [])
    return questions if isinstance(questions, list) else []


# ============ r_format ============
TAG_ORDER_A = ["detect", "interpret", "assess", "clarify"]
TAG_ORDER_B = ["detect", "answer"]


def score_format(solution_str, annotations):
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]
    is_ambiguous = gt_type == "multipleQAs"
    expected_tags = TAG_ORDER_A if is_ambiguous else TAG_ORDER_B

    tags_present = sum(1 for tag in expected_tags
                       if f"<{tag}>" in solution_str and f"</{tag}>" in solution_str)
    if tags_present == 0:
        return 0.0

    score = 0.4 * (tags_present / len(expected_tags)) # 

    positions = []
    for tag in expected_tags:
        m = re.search(f"<{tag}>", solution_str)
        positions.append(m.start() if m else float('inf'))
    if positions == sorted(positions):
        score += 0.3

    if is_ambiguous:
        json_score = 0.0
        for tag in ["interpret", "assess"]:
            m = re.search(f"<{tag}>(.*?)</{tag}>", solution_str, re.DOTALL)
            if m:
                try:
                    json.loads(m.group(1).strip())
                    json_score += 0.5
                except (json.JSONDecodeError, ValueError):
                    pass
        score += 0.3 * json_score
    else:
        detect_m = re.search(r"<detect>(.*?)</detect>", solution_str, re.DOTALL)
        if detect_m and "NO_AMBIGUITY" in detect_m.group(1):
            score += 0.3

    return min(score, 1.0)


# ============ r_detect ============
def score_detect(solution_str, annotations):
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]
    is_ambiguous = gt_type == "multipleQAs"

    has_interpret = "<interpret>" in solution_str and "</interpret>" in solution_str
    detect_match = re.search(r"<detect>(.*?)</detect>", solution_str, re.DOTALL)
    has_no_ambiguity = False
    if detect_match:
        has_no_ambiguity = "NO_AMBIGUITY" in detect_match.group(1)

    model_says_ambiguous = has_interpret and not has_no_ambiguity
    model_says_unambiguous = has_no_ambiguity and not has_interpret

    if is_ambiguous and model_says_ambiguous:
        return 1.0
    elif not is_ambiguous and model_says_unambiguous:
        return 1.0
    elif is_ambiguous and model_says_unambiguous:
        return -0.5
    elif not is_ambiguous and model_says_ambiguous:
        return -0.3
    else:
        return 0.0


# ============ r_interpret ============
def _extract_interpretations(solution_str):
    m = re.search(r"<interpret>(.*?)</interpret>", solution_str, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(1).strip())
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def score_interpret(solution_str, annotations, question, judge_url, judge_model):
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]

    if gt_type == "singleAnswer":
        return 1.0 if "<interpret>" not in solution_str else 0.0

    interps = _extract_interpretations(solution_str)
    if interps is None:
        return 0.0

    n = len(interps)
    if n < 2:
        return 0.1

    gold_interps = get_gold_interpretations({"annotations": annotations})
    if not gold_interps:
        rule_score = 1.0 if 2 <= n <= 5 else 0.5
        return rule_score * 0.5

    # Rule score
    n_gold = len(gold_interps)
    n_diff = abs(n - n_gold)
    rule_score = max(0.2, 1.0 - n_diff * 0.2)

    # Judge coverage
    model_interps = [i.get("interpretation", str(i)) if isinstance(i, dict) else str(i) for i in interps]
    model_str = json.dumps(model_interps, ensure_ascii=False)

    if len(gold_interps) <= 1:
        judge_score = 1.0
    else:
        covered = 0
        for gold_interp in gold_interps:
            prompt = JUDGE_COVERAGE_PROMPT.format(
                question=question, model=model_str, gold_interp=gold_interp)
            resp = request_judge(judge_url, judge_model, prompt)
            if resp.lower().startswith("yes"):
                covered += 1
        judge_score = covered / len(gold_interps)

    return 0.3 * rule_score + 0.7 * judge_score


# ============ r_utility ============
def score_utility(solution_str, annotations, question, judge_url, judge_model):
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]

    if gt_type == "singleAnswer":
        return 1.0 if "<clarify>" not in solution_str else 0.0

    clarify_m = re.search(r"<clarify>(.*?)</clarify>", solution_str, re.DOTALL)
    if not clarify_m:
        return 0.0
    clarify = clarify_m.group(1).strip()

    words = clarify.split()
    if len(words) > 30:
        rule_score = 0.5
    elif len(words) < 3:
        rule_score = 0.2
    elif not clarify.endswith("?"):
        rule_score = 0.7
    else:
        rule_score = 1.0

    gold_interps = get_gold_interpretations({"annotations": annotations})
    if not gold_interps:
        return rule_score

    gold_interps_str = "\n".join(f"- {g}" for g in gold_interps)
    prompt = JUDGE_UTILITY_PROMPT.format(
        question=question, clarify=clarify, gold_interps_str=gold_interps_str)
    resp = request_judge(judge_url, judge_model, prompt)
    judge_score = 1.0 if resp.strip().lower().startswith("yes") else 0.0

    return 0.3 * rule_score + 0.7 * judge_score


# ============ Total reward ============
def compute_total(r_format, r_detect, r_interpret, r_utility):
    quality = W_FORMAT * r_format + W_INTERPRET * r_interpret + W_UTILITY * r_utility
    if r_detect == 1.0:
        return quality
    elif r_detect >= 0:
        return quality * 0.3
    else:
        return 0.0


def evaluate_sample(sample, judge_url, judge_model):
    response = sample.get("response", "")
    question = sample["question"]
    annotations = sample["annotations"]

    if "</think>" in response:
        response = response.split("</think>")[-1].strip()

    r_format = score_format(response, annotations)
    r_detect = score_detect(response, annotations)
    r_interpret = score_interpret(response, annotations, question, judge_url, judge_model)
    r_utility = score_utility(response, annotations, question, judge_url, judge_model)
    total = compute_total(r_format, r_detect, r_interpret, r_utility)

    return {
        "r_format": r_format,
        "r_detect": r_detect,
        "r_interpret": r_interpret,
        "r_utility": r_utility,
        "total": total,
        "type": get_type(sample),
    }


def evaluate_all(args):
    output_path = EVAL_DIR / "output" / f"{Path(args.model_name).name}.{args.dataset}"
    if not output_path.exists():
        print(f"Error: {output_path} not found. Run get_response.py first.")
        return

    with open(output_path, "r") as f:
        samples = [json.loads(line) for line in f]

    print(f"Evaluating {len(samples)} samples from {args.model_name}")

    # Concurrent evaluation
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrent) as executor:
        futures = {executor.submit(evaluate_sample, s, args.judge_url, args.judge_model): s
                   for s in samples}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(samples), desc="Eval"):
            results.append(future.result())

    # Aggregate overall scores
    all_scores = defaultdict(list)
    for r in results:
        for k in ["r_format", "r_detect", "r_interpret", "r_utility", "total"]:
            all_scores[k].append(r[k])

    # Detection F1 (binary: ambiguous vs unambiguous)
    tp = sum(1 for r in results if r["type"] == "multipleQAs" and r["r_detect"] == 1.0)
    fn = sum(1 for r in results if r["type"] == "multipleQAs" and r["r_detect"] != 1.0)
    fp = sum(1 for r in results if r["type"] != "multipleQAs" and r["r_detect"] != 1.0)
    tn = sum(1 for r in results if r["type"] != "multipleQAs" and r["r_detect"] == 1.0)
    det_precision = tp / max(tp + fp, 1)
    det_recall = tp / max(tp + fn, 1)
    det_f1 = 2 * det_precision * det_recall / max(det_precision + det_recall, 1e-6)

    # Print report
    print(f"\n{'='*60}")
    print(f"  IntentDisambigRL Evaluation Report")
    print(f"  Model: {args.model_name}")
    print(f"  Dataset: {args.dataset} ({len(samples)} samples)")
    print(f"{'='*60}")

    print(f"\n  [Overall] (n={len(samples)})")
    for k in ["total", "r_format", "r_detect", "r_interpret", "r_utility"]:
        print(f"    {k:>12}: {np.mean(all_scores[k]):.4f}")

    print(f"\n  [Detection F1]")
    print(f"    Precision: {det_precision:.4f}  Recall: {det_recall:.4f}  F1: {det_f1:.4f}")
    print(f"    (TP={tp}, FP={fp}, FN={fn}, TN={tn})")
    print(f"{'='*60}\n")

    # Save report
    report_dir = EVAL_DIR / "report"
    report_dir.mkdir(exist_ok=True)
    metrics = {
        "model": args.model_name, "dataset": args.dataset, "total_samples": len(samples),
        "overall": {k: float(np.mean(all_scores[k])) for k in all_scores},
        "detection_f1": det_f1, "detection_precision": det_precision, "detection_recall": det_recall,
    }
    report_path = report_dir / f"{Path(args.model_name).name}.{args.dataset}.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IntentDisambigRL Evaluation (Reward-Aligned)")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="test_data.jsonl")
    parser.add_argument("--judge_url", type=str, required=True, help="Judge model vllm server")
    parser.add_argument("--judge_model", type=str, default="Qwen2.5-14B-Instruct")
    parser.add_argument("--concurrent", type=int, default=64)
    args = parser.parse_args()
    evaluate_all(args)
