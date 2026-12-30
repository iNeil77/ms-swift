# GRPO with rollouts through a bounded, evicting KV cache. The training forward replays the eviction decisions
# of each rollout, so the trainer scores the tokens under the function they were sampled from.
# See docs/source_en/Instruction/Fixed-state-training.md
#
# Every optimizer step uses 8 prompts with 8 completions each: one prompt group per GPU, whose prompt is read
# into the cache once, and one completion per forward and backward pass.
# 8 * H200, Qwen3-4B, prompts of 32k to 64k tokens, completions of up to 1024 tokens: 8 * 68GiB, 251s/it.
# `--gradient_accumulation_steps 32` puts 4 prompts on every GPU, which decodes 4 times the rows in the same time.
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --dataset '<your dataset>' \
    --external_plugins '<your reward plugin>.py' \
    --reward_funcs '<your reward>' \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --max_length 131072 \
    --max_completion_length 1024 \
    --num_generations 8 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-6 \
    --temperature 1.0 --top_k -1 --top_p 1.0 \
    --kv_evict_policy h2o \
    --kv_cache_length 16384 \
    --kv_grace_period 1024 \
    --reuse_rollout_logps true \
    --output_dir output
