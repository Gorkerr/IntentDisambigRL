"""IntentDisambig Reward Manager for verl RL training.
"""
import json
import os
import re
from collections import defaultdict

import torch

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager
from verl.workers.reward_manager.utils.disambig_format_util import score_format
from verl.workers.reward_manager.utils.disambig_detect_util import score_detect
from verl.workers.reward_manager.utils.disambig_interpret_util import compute_interpret_rewards
from verl.workers.reward_manager.utils.disambig_utility_util import compute_utility_rewards

# Weights (detect as gate, not independent reward)
W_FORMAT = 0.2
W_INTERPRET = 0.40
W_UTILITY = 0.40


def _clean_response(solution_str: str) -> str:
    """Strip thinking content from response."""
    solution_str = solution_str.strip()
    if not solution_str.startswith("<think>"):
        solution_str = "<think>\n" + solution_str
    return re.sub(r"<think>.*?</think>", "", solution_str, flags=re.DOTALL).strip()


@register("intent_disambig")
class IntentDisambigRewardManager(AbstractRewardManager):
    """Reward manager for intent disambiguation RL training."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", **kwargs):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.reward_fn_key = reward_fn_key

    def __call__(self, data: DataProto, global_steps: int = 0, return_dict: bool = False):
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        samples = []
        valid_response_lengths = []

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:] # left pad

            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            response_ids = data_item.batch["responses"][:valid_response_length]
            
            response_str = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)

            question = data_item.non_tensor_batch.get("question", "")
            annotations = data_item.non_tensor_batch.get("annotations", "{}")
            if isinstance(annotations, str):
                try:
                    annotations = json.loads(annotations)
                except (json.JSONDecodeError, ValueError):
                    annotations = {}

            clean = _clean_response(response_str)
            r_format = score_format(clean, annotations)
            r_detect = score_detect(clean, annotations)

            samples.append({
                "prompt": prompt_str,
                "clean": clean,
                "question": question,
                "annotations": annotations,
                "response": response_str,
                "r_format": r_format,
                "r_detect": r_detect,
            })
            valid_response_lengths.append(valid_response_length)

        interpret_scores = compute_interpret_rewards(samples)
        utility_scores = compute_utility_rewards(samples)

        rollout_records = []
        for i, s in enumerate(samples):
            r_format = s["r_format"]
            r_detect = s["r_detect"]
            r_interpret = interpret_scores[i]
            r_utility = utility_scores[i]

            quality = W_FORMAT * r_format + W_INTERPRET * r_interpret + W_UTILITY * r_utility
            if r_detect == 1.0:
                total = quality  # 能正确检测到歧义，不惩罚
            elif r_detect >= 0:
                total = quality * 0.3  # r_detect为0，识别模糊，需要惩罚
            else:
                # r_detect < 0: 识别错误，直接为负数
                total = 0.0

            score = {"score": total, "r_format": r_format, "r_detect": r_detect, "r_interpret": r_interpret, "r_utility": r_utility}
            for key, value in score.items():
                reward_extra_info[key].append(value)

            reward_tensor[i, valid_response_lengths[i] - 1] = total

            rollout_records.append({
                "prompt_str": s["prompt"],
                "response_str": s["response"],
                "question": s["question"],
                "annotations": s["annotations"],
                **score,
            })

        # Save rollout data
        try:
            os.makedirs("./rollout_data", exist_ok=True)
            with open(f"./rollout_data/rollout_data_step_{global_steps}.jsonl", "w") as fout:
                for item in rollout_records:
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[intent_disambig] Failed to save rollout data: {e}")

        if return_dict:
            return reward_tensor, reward_extra_info
        return reward_tensor
