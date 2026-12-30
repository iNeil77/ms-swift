# Supervised fine-tuning through a bounded, evicting KV cache (the policies of awslabs/keys_values).
# Every sequence is read in chunks of `kv_prefill_chunk_size` tokens through a cache of `kv_cache_length` slots;
# the eviction decisions are taken inside the training forward and held fixed for the gradient.
# See docs/source_en/Instruction/Fixed-state-training.md
#
# 8 * H200, Qwen3-4B, sequences of 64k to 128k tokens, one per GPU: 8 * 74GiB, 55.8s/it (dense: 67s/it)
# Shorter sequences: several per GPU with `--per_device_train_batch_size 2 --padding_free true --attn_impl flash_attn`
# (32k to 64k tokens: 8 * 68GiB, 33.8s/it for 16 sequences).

# Tokenise once with all cores.
swift export \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --dataset '<your long-context dataset>' \
    --max_length 131072 \
    --dataset_num_proc 96 \
    --to_cached_dataset true \
    --output_dir ./cached_dataset

NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --cached_dataset ./cached_dataset/train \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --max_length 131072 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-5 \
    --num_train_epochs 1 \
    --kv_evict_policy h2o \
    --kv_cache_length 16384 \
    --kv_grace_period 1024 \
    --kv_prefill_chunk_size 1024 \
    --dataloader_num_workers 8 \
    --output_dir output
