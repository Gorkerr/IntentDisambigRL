#!/usr/bin/env bash
# IntentDisambigRL SFT 训练脚本 — 适配 verl 老版本 (fsdp_sft_trainer)
#
# Usage:
#   bash run_sft.sh
#   USE_PEFT=1 LORA_RANK=32 bash run_sft.sh   # LoRA模式
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
DATA_DIR="$PROJECT_DIR/data"

# === 模型路径 ===
MODEL_PATH=${MODEL_PATH:-/root/models/Qwen3-8B}

# === 训练超参 ===
NPROC=${NPROC:-8}
USE_PEFT=${USE_PEFT:-0}
SP_SIZE=${SP_SIZE:-1}
LR=${LR:-1e-5}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-5}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-2}
# 如果要使用 LoRA，开启 USE_PEFT 并设置 LORA_RANK
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-16}

# === 输出路径 ===
SAVE_PATH=${SAVE_PATH:-/root/output/sft-ckpts}
LOG_FILE=${LOG_FILE:-"${SCRIPT_DIR}/sft.log"}

# === 构建额外参数 ===
extra_args=()
if [ "${USE_PEFT}" = "1" ]; then
    extra_args+=(
        "model.lora_rank=${LORA_RANK}"
        "model.lora_alpha=${LORA_ALPHA}"
        "model.target_modules=all-linear"
    )
fi

torchrun --standalone --nnodes=1 --nproc_per_node=${NPROC} \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="$DATA_DIR/sft_train.parquet" \
    data.val_files="$DATA_DIR/sft_val.parquet" \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.enable_thinking_key=enable_thinking \
    data.train_batch_size=64 \
    data.micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    data.max_length=8192 \
    data.truncation=right \
    model.partial_pretrain="${MODEL_PATH}" \
    model.enable_gradient_checkpointing=True \
    model.trust_remote_code=False \
    model.strategy=fsdp2 \
    optim.lr=${LR} \
    optim.lr_scheduler=cosine \
    optim.warmup_steps_ratio=0.1 \
    ulysses_sequence_parallel_size=${SP_SIZE} \
    use_remove_padding=False \
    trainer.default_local_dir="${SAVE_PATH}" \
    trainer.project_name="IntentDisambigRL-SFT" \
    trainer.experiment_name="qwen3-8b-disambig-sft" \
    trainer.logger='["tensorboard"]' \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.save_freq=26 \
    trainer.test_freq=5 \
    "${extra_args[@]}" > "${LOG_FILE}" 2>&1 &
