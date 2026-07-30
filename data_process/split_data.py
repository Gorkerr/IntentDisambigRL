"""
将 train.jsonl + validation.jsonl 合并后按比例拆分为 sft.jsonl / rl.jsonl / test.jsonl
"""

# 共有12038条样本
# multipleQAs: 5813条，singleAnswer: 6221条

# train.jsonl + validation.jsonl -> sft.jsonl + rl.jsonl + test.jsonl

# rl.jsonl: 4000条，multi:single=3:2
# sft.jsonl: 7000条，multi:single=3:4，共7000条
# test.jsonl: 1000条，multi:single=1:1

"""
    数据来源：hugging face上的sewon/ambig_q数据集

    数据集中的每条样本格式如下：

    {
    "id": "-4469503464110108318",
    "question": "When did the simpsons first air on television?",
    "annotations": {
      "type": ["multipleQAs"],
      "answer": [[]],
      "qaPairs": [{
        "question": [
          "When did the Simpsons first air on television as an animated short on the Tracey Ullman Show?",
          "When did the Simpsons first air as a half-hour prime time show?"
        ],
        "answer": [
          ["April 19, 1987"],
          ["December 17, 1989"]
        ]
      }]
    },
    查看过的文档标题
    "viewed_doc_titles": ["The Simpsons"],
    "used_queries": {
      "query": ["When did the simpsons first air on television?"],
      "results": [{...}]  // 包含搜索结果的标题和片段
    },
    "nq_answer": ["December 17 , 1989"],
    "nq_doc_title": "The Simpsons"
  }

"""


import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
random.seed(42)

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def get_type(sample):
    anno_type = sample["annotations"]["type"]
    if isinstance(anno_type, list):
        return anno_type[0]
    return anno_type

def split_dataset():
    # 合并 train + validation
    all_data = load_jsonl(DATA_DIR / "train.jsonl") + load_jsonl(DATA_DIR / "validation.jsonl")
    print(f"Total samples: {len(all_data)}")

    # 按类型分组
    multi = [s for s in all_data if get_type(s) == "multipleQAs"]
    single = [s for s in all_data if get_type(s) == "singleAnswer"]
    print(f"multipleQAs: {len(multi)}, singleAnswer: {len(single)}")

    random.shuffle(multi)
    random.shuffle(single)

    # 分配策略：先给test留~1000条(50:50)，再按优先级分配multi
    # RL的multi比例对训练效果更关键，优先保障RL的60:40
    test_multi = 500
    test_single = 538

    remaining_multi = len(multi) - test_multi   # 5317
    remaining_single = len(single) - test_single  # 5683

    # RL: 4000条, 目标60:40
    rl_total = 4000
    rl_multi = min(int(rl_total * 0.6), remaining_multi)  # 2400
    rl_single = rl_total - rl_multi                        # 1600

    remaining_multi -= rl_multi   # 2917
    remaining_single -= rl_single  # 4083

    # SFT: 剩余的全给SFT（目标70:30，但受限于multi剩余量）
    sft_multi = remaining_multi                            # 2917
    sft_single = remaining_single                          # 4083
    sft_total = sft_multi + sft_single                     # 7000

    print(f"\nSplit plan (actual ratios):")
    print(f"  SFT:  {sft_multi} multi + {sft_single} single = {sft_total} (multi {sft_multi*100//sft_total}%)")
    print(f"  RL:   {rl_multi} multi + {rl_single} single = {rl_total} (multi {rl_multi*100//rl_total}%)")
    print(f"  Test: {test_multi} multi + {test_single} single = {test_multi+test_single} (multi {test_multi*100//(test_multi+test_single)}%)")

    # 切分
    sft_data = multi[:sft_multi] + single[:sft_single]

    rl_data = (multi[sft_multi:sft_multi + rl_multi] +
               single[sft_single:sft_single + rl_single])
               
    test_data = (multi[sft_multi + rl_multi:sft_multi + rl_multi + test_multi] +
                 single[sft_single + rl_single:sft_single + rl_single + test_single])

    random.shuffle(sft_data)
    random.shuffle(rl_data)
    random.shuffle(test_data)

    # 写出
    for name, data in [("sft.jsonl", sft_data), ("rl.jsonl", rl_data), ("test.jsonl", test_data)]:
        out_path = DATA_DIR / name
        with open(out_path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        m = sum(1 for s in data if get_type(s) == "multipleQAs")
        print(f"Written {out_path.name}: {len(data)} samples (multi={m}, single={len(data)-m})")


if __name__ == "__main__":
    split_dataset()
