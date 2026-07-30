"""R_utility: Clarification question quality (rule + judge)."""
import re
import json
import concurrent.futures
from .disambig_judge_client import request_judge

# case
"""
<assess>
[
  {"id": 1, "probability": 0.3, "reasoning": "A minority of users specifically know about and are asking about the Tracey Ullman shorts. The phrasing 'first air' with emphasis on 'first' could target the earliest appearance."},
  {"id": 2, "probability": 0.7, "reasoning": "Most people associate 'The Simpsons' with the standalone Fox series. When asking when a show 'first aired', users typically mean its series premiere."}
]
</assess>

<clarify>
Are you asking about the 1987 Tracey Ullman Show shorts or the 1989 standalone series premiere?
</clarify>
"""

def _extract_clarify(solution_str: str):
    """Extract clarification question from <clarify> block."""
    m = re.search(r"<clarify>(.*?)</clarify>", solution_str, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def _get_gold_interpretations(annotations: dict):
    """Extract gold interpretations from annotations.qaPairs[0].question."""
    qa_pairs = annotations.get("qaPairs", [])
    if not qa_pairs:
        return []
    first = qa_pairs[0]
    questions = first.get("question", [])
    return questions if isinstance(questions, list) else []


JUDGE_UTILITY_PROMPT = """Does this clarification question help distinguish between the possible interpretations of the ambiguous query?

Original question: {question}
Clarification question: "{clarify}"
Gold interpretations:
{gold_interps_str}

A good clarification question lets the user indicate which interpretation they meant with a single answer.

Example 1:
Original: "When did the simpsons first air?"
Gold interpretations:
- When did The Simpsons first appear as shorts on The Tracey Ullman Show?
- When did The Simpsons premiere as a standalone series?
Clarification: "Are you asking about the 1987 Tracey Ullman shorts or the 1989 standalone series?"
Answer: Yes

Example 2:
Original: "When did the simpsons first air?"
Gold interpretations:
- When did The Simpsons first appear as shorts on The Tracey Ullman Show?
- When did The Simpsons premiere as a standalone series?
Clarification: "Are you interested in animated TV shows?"
Answer: No

Respond with ONLY: Yes or No"""


def _judge_clarify_quality(clarify: str, gold_interps: list, question: str) -> float:
    """Ask judge if clarification question helps disambiguate. Returns 1.0 or 0.0."""
    gold_interps_str = "\n".join(f"- {g}" for g in gold_interps)
    prompt = JUDGE_UTILITY_PROMPT.format(
        question=question,
        clarify=clarify,
        gold_interps_str=gold_interps_str,
    )
    resp = request_judge(prompt, max_tokens=8)
    return 1.0 if resp.strip().lower().startswith("yes") else 0.0


def score_utility(solution_str: str, annotations: dict, question: str = "") -> float:
    """Score clarification question quality.

    Args:
        solution_str: model output (think stripped)
        annotations: raw AmbigQA annotations dict
        question: original user question
    """
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]

    if gt_type == "singleAnswer":
        return 1.0 if "<clarify>" not in solution_str else 0.0

    clarify = _extract_clarify(solution_str)
    if clarify is None:
        return 0.0

    words = clarify.split()
    if len(words) > 30:
        rule_score = 0.5  # 过长
    elif len(words) < 3:
        rule_score = 0.2  # 过短
    elif not clarify.endswith("?"):
        rule_score = 0.7  # 未以问号结尾
    else:
        rule_score = 1.0

    gold_interps = _get_gold_interpretations(annotations)
    if not gold_interps:
        return rule_score

    judge_score = _judge_clarify_quality(clarify, gold_interps, question)

    return 0.3 * rule_score + 0.7 * judge_score


def compute_utility_rewards(samples: list) -> list:
    """Batch compute utility rewards concurrently.

    Args:
        samples: list of dicts with keys: clean, annotations, question
    Returns:
        list of float scores in same order
    """
    def _score_one(s):
        try:
            return score_utility(s["clean"], s["annotations"], s["question"])
        except Exception as e:
            print(f"[utility] scoring error: {e}")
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
                print(f"[utility] future error sample {idx}: {e}")
                results[idx] = 0.0
    return results
