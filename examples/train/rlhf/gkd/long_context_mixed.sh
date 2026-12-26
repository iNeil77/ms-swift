# GKD on long packed sequences: distilled rows (with `teacher_prompt`) mixed with regular-text rows
# (`"distill": false`, cross-entropy only), an EMA teacher, Ulysses sequence parallel, FSDP2 and the
# fused Liger loss. Launch the same command on every node with its own NODE_RANK.
#
# `--packing true` groups rows into packs of up to `max_length` tokens, one per step, keeping both
# the student and the (longer) teacher sequence within that budget. `--cached_dataset` takes a
# cache from `swift export --to_cached_dataset`; its rows are trained with cross-entropy only
# unless they carry a `teacher_prompt`.
# `sequence_parallel_size` must divide the model's number of key/value heads (Ulysses only).
NNODES=2 \
NODE_RANK=0 \
MASTER_ADDR=127.0.0.1 \
MASTER_PORT=29500 \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rlhf \
    --rlhf_type gkd \
    --model Qwen/Qwen3-0.6B \
    --dataset neighborhood.jsonl \
    --cached_dataset /path/to/text_cache/train \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --attn_impl flash_attn \
    --fsdp fsdp2 \
    --use_liger_kernel true \
    --sequence_parallel_size 4 \
    --packing true \
    --packing_num_proc 32 \
    --max_length 131072 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --teacher_ema_decay 0.999 \
    --lmbda 0 \
    --beta 0 \
    --temperature 1.0 \
    --sft_alpha 0.5 \
    --text_alpha 1.0 \
    --learning_rate 1e-5 \
    --lr_scheduler_type warmup_stable_decay \
    --lr_scheduler_kwargs '{"num_decay_steps": 0, "min_lr_ratio": 0.02}' \
    --warmup_ratio 0.05 \
    --num_train_epochs 1 \
    --split_dataset_ratio 0.002 \
    --eval_strategy steps \
    --eval_steps 50 \
    --save_steps 200 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --dataloader_num_workers 8 \
    --output_dir output/gkd-long-context
