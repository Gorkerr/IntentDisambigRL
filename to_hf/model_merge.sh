set -x

step=${1:-80}

local_dir="/root/output/grpo-ckpts/global_step_${step}/actor"
hf_path="/root/output/grpo-ckpts/global_step_${step}/actor/huggingface"

output_path="/root/output/grpo-ckpts/hf_global_step_${step}"

python3 legacy_model_merger.py merge \
    --backend=fsdp \
    --local_dir=$local_dir \
    --hf_model_path=$hf_path \
    --target_dir=$output_path
