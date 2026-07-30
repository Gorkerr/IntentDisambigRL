#!/usr/bin/env bash
# IntentDisambigRL GRPO 训练脚本
set -x

ulimit -n 65535

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((29500 + RANDOM % 1000))
export DIST_INIT_METHOD="tcp://$MASTER_ADDR:$MASTER_PORT"

export HYDRA_FULL_ERROR=1

# Judge 模型服务地址
export JUDGE_SERVER=${JUDGE_SERVER:-127.0.0.1:8001}
export JUDGE_MODEL=${JUDGE_MODEL:-Qwen2.5-14B-Instruct}

ACTOR_MODEL_PATH="${ACTOR_MODEL_PATH:-/root/output/sft-ckpts/global_step_78/huggingface}"
SAVE_PATH="${SAVE_PATH:-/root/output/grpo-ckpts}"
DATA_DIR="/root/IntentDisambigRL/data"  # 记得替换

# stop all verl processes
ray stop --force 2>/dev/null
pkill -f "verl.trainer.main_ppo" 2>/dev/null
sleep 2

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.prompt_key=prompt \
    data.train_files=$DATA_DIR/rl_rebalanced_train.parquet \
    data.val_files=$DATA_DIR/rl_rebalanced_train.parquet \
    data.train_batch_size=32 \
    data.max_prompt_length=4096 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=False \
    data.truncation='right' \
    data.return_raw_chat=True \
    data.shuffle=True \
    actor_rollout_ref.model.path=$ACTOR_MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=5e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=1e-4 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward_model.reward_manager=intent_disambig \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.default_local_dir=$SAVE_PATH \
    trainer.project_name=IntentDisambigRL-GRPO \
    trainer.experiment_name=qwen3-8b-disambig-grpo \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.resume_mode=disable \
    trainer.total_epochs=2 \
    actor_rollout_ref.rollout.update_weights_bucket_megabytes=512 $@ > grpo.log 2>&1 &
