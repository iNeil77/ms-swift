# Continue a keys_values full fine-tuning run in ms-swift (and the reverse).
# 1. An ms-swift checkpoint of the same model at the same step is needed as a template: it supplies the step
#    counters, the scheduler state and the tokenizer. Any data will do.
# 2. Convert the keys_values state (lit_model.pth, training_state_optimizer.pth) into that layout.
# 3. Resume. The optimizer settings must be those of the keys_values run.
# For a model whose Hugging Face checkpoint ties the output layer to the embedding (Qwen3, SmolLM2), use a copy
# of the model directory with "tie_word_embeddings": false in config.json: keys_values trains two matrices.
KV_STATE=out/keys_values/step-000004
MODEL=models/qwen3_0.6b_untied
COMMON="--model $MODEL --model_type qwen3 --template qwen3_nothinking --tuner_type full --torch_dtype float32 --fp16 false \
    --dataset <your dataset> --per_device_train_batch_size 1 --learning_rate 1e-5 --lr_scheduler_type constant \
    --weight_decay 0 --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8 --max_grad_norm 0 --optim adamw_torch \
    --train_dataloader_shuffle false --dataset_shuffle false --save_only_model false \
    --kv_evict_policy lastrec --kv_cache_length 512 --kv_prefill_chunk_size 128 --add_version false"

swift sft $COMMON --max_steps 4 --save_steps 4 --output_dir output/template
python scripts/utils/convert_keys_values_checkpoint.py kv2hf $KV_STATE output/template/checkpoint-4 output/from_kv/checkpoint-4
swift sft $COMMON --max_steps 8 --save_steps 4 --output_dir output/continued \
    --resume_from_checkpoint output/from_kv/checkpoint-4

# The reverse: an ms-swift checkpoint as a keys_values state (LITGPT_DIR is the LitGPT checkpoint of the model).
# python scripts/utils/convert_keys_values_checkpoint.py hf2kv output/continued/checkpoint-8 $LITGPT_DIR out/keys_values/from_swift
