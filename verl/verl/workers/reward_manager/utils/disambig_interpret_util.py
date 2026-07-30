"""R_interpret: JSON parsing rules + judge coverage evaluation."""
import re
import json
import concurrent.futures
from .disambig_judge_client import request_judge


def _extract_interpretations(solution_str: str):
    """Extract interpretations list from <interpret> block."""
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


def _get_gold_interpretations(annotations: dict):
    """Extract gold interpretations from annotations.qaPairs[0].question."""
    qa_pairs = annotations.get("qaPairs", [])
    if not qa_pairs:
        return []
    first = qa_pairs[0]
    questions = first.get("question", [])
    return questions if isinstance(questions, list) else []


JUDGE_COVERAGE_PROMPT = """You are checking whether a set of model-generated interpretations covers a specific gold-standard interpretation of an ambiguous question.

Original question: {question}

Model's interpretations:
{model}

Gold interpretation to check: "{gold_interp}"

Does any of the model's interpretations semantically cover this gold interpretation? (They don't need to be verbatim, just convey the same meaning/distinction.)

Respond with ONLY: Yes or No"""


def _judge_coverage(model_interps: list, gold_interps: list, question: str) -> float:
    """For each gold interpretation, ask judge if model covers it. Return covered/total."""
    model_str = json.dumps(model_interps, ensure_ascii=False)

    if len(gold_interps) <= 1:
        return 1.0
        
    covered = 0

    for gold_interp in gold_interps:
        prompt = JUDGE_COVERAGE_PROMPT.format(
            question=question,
            model=model_str,
            gold_interp=gold_interp,
        )
        resp = request_judge(prompt, max_tokens=8)
        if resp.lower().startswith("yes"):
            covered += 1

    return covered / len(gold_interps)


def score_interpret(solution_str: str, annotations: dict, question: str = "") -> float:
    """Score interpretation quality: rule-based structure + judge coverage.

    Args:
        solution_str: model output (think stripped)
        annotations: raw AmbigQA annotations dict
        question: original user question
    """
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]

    if gt_type == "singleAnswer":
        return 1.0 if "<interpret>" not in solution_str else 0

    interps = _extract_interpretations(solution_str)
    if interps is None:
        return 0.0

    n = len(interps)
    if n < 2:
        return 0.1

    gold_interps = _get_gold_interpretations(annotations)
    if not gold_interps:
        # No gold, just reward reasonable count
        rule_score = 1.0 if 2 <= n <= 5 else 0.5
        return rule_score * 0.5

    # Rule score: 个数越接近分越高
    n_gold = len(gold_interps)
    n_diff = abs(n - n_gold)
    rule_score = max(0.2, 1.0 - n_diff * 0.2)

    model_interps = [i.get("interpretation", str(i)) if isinstance(i, dict) else str(i) for i in interps]

    judge_score = _judge_coverage(model_interps, gold_interps, question)

    return 0.3 * rule_score + 0.7 * judge_score


def compute_interpret_rewards(samples: list) -> list:
    """Batch compute interpret rewards concurrently.

    Args:
        samples: list of dicts with keys: clean, annotations, question
    Returns:
        list of float scores in same order
    """
    def _score_one(s):
        try:
            return score_interpret(s["clean"], s["annotations"], s["question"])
        except Exception as e:
            print(f"[interpret] scoring error: {e}")
            return 0.0

    max_workers = min(64, len(samples))
    results = [0.0] * len(samples)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(_score_one, s): i for i, s in enumerate(samples)}
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                print(f"[interpret] future error sample {idx}: {e}")
                results[idx] = 0.0
    return results
