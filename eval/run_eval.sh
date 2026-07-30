#!/bin/bash
set -x

# === 配置 ===
# 被评测模型
base_url=${BASE_URL:-127.0.0.1:8000}
model_name=${MODEL_NAME:-/root/output/grpo-ckpts/hf_global_step_80}

# Judge 模型（与 reward 训练时同一个）
judge_url=${JUDGE_URL:-127.0.0.1:8001}
judge_model=${JUDGE_MODEL:-Qwen2.5-14B-Instruct}

# 数据集
dataset=${DATASET:-test_data.jsonl}

# 并发数
concurrent=${CONCURRENT:-256}

cd "$(dirname "$0")"

# === 1. 抓取模型 response ===
python get_response.py \
  --base_url $base_url \
  --model_name $model_name \
  --dataset $dataset \
  --concurrent $concurrent

# === 2. 运行评测 ===
mkdir -p report

python3 disambig_eval.py \
  --model_name $model_name \
  --dataset $dataset \
  --judge_url $judge_url \
  --judge_model $judge_model \
  --concurrent $concurrent
