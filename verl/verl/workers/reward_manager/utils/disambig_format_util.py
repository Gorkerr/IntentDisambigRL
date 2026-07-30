"""R_format: XML tag structure and JSON parsability checks (ground-truth aware)."""
import re
import json


TAG_ORDER_A = ["detect", "interpret", "assess", "clarify"]
TAG_ORDER_B = ["detect", "answer"]


def score_format(solution_str: str, annotations: dict) -> float:
    """Check XML tag completeness, ordering, and JSON parsability.

    Uses annotations['type'] to determine expected path.
    """
    gt_type = annotations.get("type", "")
    if isinstance(gt_type, list):
        gt_type = gt_type[0]
    is_ambiguous = gt_type == "multipleQAs"

    expected_tags = TAG_ORDER_A if is_ambiguous else TAG_ORDER_B

    # Check tag presence
    tags_present = 0
    for tag in expected_tags:
        if f"<{tag}>" in solution_str and f"</{tag}>" in solution_str:
            tags_present += 1
    if tags_present == 0:
        return 0.0

    score = 0.4 * (tags_present / len(expected_tags))  # 40% for tag presence

    # Check tag ordering
    positions = []
    for tag in expected_tags:
        m = re.search(f"<{tag}>", solution_str)
        if m:
            positions.append(m.start())
        else:
            positions.append(float('inf'))
    if positions == sorted(positions):
        score += 0.3  # 30% for correct ordering

    # Check JSON parsability in interpret/assess blocks (only for Path A)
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
        score += 0.3 * json_score  # 30% for valid JSON in interpret/assess
    else:
        # Path B: check NO_AMBIGUITY in detect block
        detect_m = re.search(r"<detect>(.*?)</detect>", solution_str, re.DOTALL)
        if detect_m and "NO_AMBIGUITY" in detect_m.group(1):
            score += 0.3
        else:
            score += 0.0  # Wrong content for Path B

    return min(score, 1.0)
