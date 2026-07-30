"""R_detect: Path correctness rule checks."""
import re


def score_detect(solution_str: str, annotations: dict) -> float:
    """Check if model correctly chose Path A (ambiguous) or Path B (unambiguous).

    Args:
        solution_str: model output (think stripped)
        annotations: raw AmbigQA annotations dict with 'type', 'qaPairs', etc.
    """
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]

    is_ambiguous = gt_type == "multipleQAs"

    has_interpret = "<interpret>" in solution_str and "</interpret>" in solution_str
    detect_match = re.search(r"<detect>(.*?)</detect>", solution_str, re.DOTALL)
    has_no_ambiguity = False
    if detect_match:
        has_no_ambiguity = "NO_AMBIGUITY" in detect_match.group(1)

    model_says_ambiguous = has_interpret and not has_no_ambiguity  # 有歧义
    model_says_unambiguous = has_no_ambiguity and not has_interpret  # 无歧义

    if is_ambiguous and model_says_ambiguous:
        return 1.0
    elif not is_ambiguous and model_says_unambiguous:
        return 1.0
    elif is_ambiguous and model_says_unambiguous:
        return -0.5  # 有歧义但模型说无歧义
    elif not is_ambiguous and model_says_ambiguous:
        return -0.3  # 无歧义但模型说有歧义
    else:
        return 0.0
