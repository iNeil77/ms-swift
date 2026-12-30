# Fixed-state training (evicting KV cache)

ms-swift can train a model through a **bounded KV cache with eviction**: every attention layer keeps at most `K` keys and values per sequence and KV head, and once the cache is full each new token overwrites a slot chosen by a policy. Generation through such a cache needs memory and decode time that depend on `K` and not on the length of the context. The policies, their scores and their parameters are those of [awslabs/keys_values](https://github.com/awslabs/keys_values).

Both supervised fine-tuning (`swift sft`) and GRPO (`swift rlhf --rlhf_type grpo`) are supported, without and with Ulysses sequence parallelism. The code is in `swift/kv_evict`.

## What is trained

A token that has been evicted is invisible to every later token of that layer and head. That is a property of the attention mask: query `q` may attend to key `k` if and only if `k` is not after `q` and `q` comes before the eviction time of `k`. The training forward is the ordinary full-sequence forward of ms-swift with this visibility rule in place of the causal mask, so

- the loss is on the tokens ms-swift would train on anyway (response tokens in SFT, completion tokens in GRPO);
- the gradient is the exact autograd gradient and flows through the whole sequence, prompt included;
- the eviction decisions themselves are discrete and are held fixed for the gradient, as in keys_values.

The two training modes differ in where the eviction times come from.

| | Eviction times | When decisions are taken |
|---|---|---|
| SFT | computed inside the training forward, by each attention layer | once per chunk of `kv_prefill_chunk_size` tokens, while the sequence is read through the cache (what keys_values trains through) |
| GRPO | recorded by the rollout engine and replayed in the trainer | per prompt chunk while the prompt is read, then after every generated token |

For GRPO this means that at the rollout weights the trainer computes the very function the tokens were sampled from: the trainer's log-probs equal the sampling log-probs up to numerical noise, so importance-sampling levels, loss types, advantage estimators, the KL term and the entropy mask work unchanged.

## Policies

| `--kv_evict_policy` | Victim | keys_values class |
|---|---|---|
| `lastrec` | the oldest token after a pinned prefix of `kv_init_grace_tokens` | `LastRecentlyInsertedKVCache` |
| `h2o` | the token with the lowest accumulated attention | `H2OKVCache` |
| `h2o_vlen` | as `h2o`, with attention weighted by the norm of the value vectors | `VLengthH2OKVCache` |

Parameters shared by SFT and GRPO:

| Argument | Default | Meaning |
|---|---|---|
| `kv_cache_length` | 4096 | `K`, slots per attention layer, sequence and KV head |
| `kv_grace_period` | 0 | score policies: the most recent tokens are kept in this many reserved slots and cannot be evicted (keys_values' drivers use `K / 16`) |
| `kv_keep_initial_fraction` | 0.05 | score policies: the first eviction after a chunk that fills the cache has no scores and starts at slot `int(K * fraction)` |
| `kv_normalize_scores` | false | score policies: divide scores by the number of queries a token has been exposed to |
| `kv_score_reset` | `as_shipped` | with a grace period, keys_values does not reset the score of a grace slot when a new token takes it; `reset` is the documented behaviour |
| `kv_init_grace_tokens` | `min(16, max(K // 8, 1))` | `lastrec`: initial tokens that are never evicted |
| `kv_prefill_chunk_size` | 1024 | chunk a sequence is read in after the first chunk (which takes up to `K` tokens) |
| `kv_max_chunk_size` | SFT: `kv_prefill_chunk_size`; GRPO: off | score policies: keys_values' `max_chunk_size`. The cache takes that many lowest-scoring slots without ordering them by score and evicts the first ones. For a chunk of that length the victims are the same; for a shorter chunk (the last one of a sequence, a decoded token) they are the lowest slot indices among those slots instead of the lowest scores. keys_values' fine-tuning driver sets it to its chunk size; `0` turns it off |
| `kv_score_kernel` | `eager` | score policies: how the attention each cached token receives is computed. `eager`: written out with float32 logits, as keys_values does. `tf32`: the same with the float32 matrix product on tensor cores (half-precision models), 1.1 to 1.2 times faster per SFT step. `sdpa` (SFT only): read off a masked attention call in the model's dtype. In a half-precision model `tf32` and `sdpa` rank nearly tied slots differently, and a different decision changes what later layers and chunks see: with `tf32` 1.5% of the eviction decisions of a sequence of 32k or 64k tokens differ from `eager` and 8% of a sequence of 128k tokens; with `sdpa` 3% at 32k |
| `replay_attn_impl` | `gather` | `dense`, `chunked` or `gather`: three implementations of the same masked attention; `gather` attends, per query chunk, only over the keys visible to it |
| `replay_attn_chunk` | 1024 | query chunk of `chunked` and `gather` |
| `replay_attn_kernel` | `sdpa` | `sdpa` (masked scaled dot product attention) or `eager` (written out; the reference, slower) |

## Supervised fine-tuning

```shell
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --dataset <long-context dataset> \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --max_length 131072 \
    --kv_evict_policy h2o \
    --kv_cache_length 16384 \
    --kv_grace_period 1024 \
    --kv_prefill_chunk_size 1024
```

Every sequence of a batch is read with its own chunks, so what a sequence is trained through does not depend on what it is padded or packed with. The final token of a sequence is a target only and is not read into the cache, as in keys_values, which is fed the sequence without it. With `--predict_with_generate true`, evaluation generates through the same cache.

The metric `kv_evicted_fraction` reports the share of (layer, head, token) entries that were evicted before the end of their sequence.

### Packing

`--packing true` and `--padding_free true` work as they do for dense training. A packed row holds several sequences; each is read through its own cache and attended to on its own, and a sequence that fits the cache is not evicted from at all. Bins of two packed rows give the losses and gradient norms of padded batches of the same two rows, step for step, in float32 (`lastrec` and `h2o`; `lastrec` also with the row split over two Ulysses ranks). Dense packing needs a flash attention implementation; with a cache the attention of a packed row is computed by `swift.kv_evict`, so `--attn_impl flash_attn` is not required. In GRPO the samples are generated during training and `--packing` flattens each micro-batch, as `--padding_free` does.

### Agreement with keys_values

`tests/kv_evict/golden/check_sft_against_keys_values.py` compares `swift sft`'s forward, gradient and a short AdamW run with files written by keys_values (commit `51bb41b`) for the same checkpoint and token sequences: float32, cache of 512 slots, chunks of 128, sequences of 1.5k to 2.5k tokens, one H200.

| Model | `lastrec` decisions | `h2o` decisions | Logits, same decisions (max abs) | Gradient (rel. L2) | 5 AdamW steps, loss | Step time against keys_values |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (7 configurations, 4 sequences) | identical | identical in 6 of 16 sequences; 2 to 302 of 4e5 eviction times differ in the others | 1e-3 | 1e-5 to 2e-4 | 4e-7 to 2e-5 | 4.0 to 5.2 times faster |
| SmolLM2-360M | identical | identical, or 4 times differ | 2e-4 | 4e-6 to 5e-6 | 1e-7 to 4e-7 | 3.6 to 4.0 times faster |
| MiniCPM5-2B | identical | identical, or 8 times differ | 1e-3 | 1e-5 to 3e-5 | 6e-7 to 8e-6 | 3.1 to 3.6 times faster |
| granite-4.2-8b | identical | 8 and 143 of 6e5 and 8e5 times differ | 3e-2 | 5e-4 to 2e-3 | not run | 2.0 to 2.3 times faster |
| Qwen3-0.6B, OctoLong rows of 18k and 23k tokens, cache 4096, chunks of 1024 | identical | 28 and 520 of 4e6 and 5e6 times differ | 2e-3 | 1e-5 to 2e-5 | not run | 2.3 to 2.6 times faster |

Peak memory is that of keys_values (with gradient checkpointing, the ms-swift default). Where `h2o` decisions differ, the first difference is two slots whose scores, as stored by keys_values, agree to 4e-7 to 4e-6 relative (2e-5 for granite, whose float32 forward is about 20 times noisier than the others': its dense logits already differ by 2e-2 to 1e-1 between two float32 implementations). keys_values ranks such slots differently on CPU and GPU as well. The AdamW column is under the decisions keys_values took at each step for `h2o`; with ms-swift's own decisions a flipped tie moves the loss by up to 1e-4 (1e-3 when only 64 tokens carry loss).

What differs between the two frameworks, and matters when a run is to be reproduced:

- **Tied embeddings.** keys_values (LitGPT) keeps the output layer and the token embedding as two parameters, also for models whose Hugging Face checkpoint ties them (Qwen3, SmolLM2). Full fine-tuning in keys_values trains them apart; per-step losses then differ from ms-swift's from the second step (3e-4 on Qwen3-0.6B). To match, set `"tie_word_embeddings": false` in the model's `config.json`. MiniCPM5 and Granite are untied in both.
- **Batches of several sequences.** keys_values pads with token 0 and has no attention mask: padding is cached, attended to and scored like any token. Here each sequence is read alone. With batch size 1 there is no difference.
- **RoPE beyond the model's maximum length.** keys_values' fine-tuning driver uses its "dynamic YaRN" encoding by default, which equals the model's own RoPE up to the model's `max_position_embeddings` and rescales the frequencies and the attention scale beyond it. ms-swift uses the model's RoPE at every length. The limit is 40960 for Qwen3-0.6B, 131072 for MiniCPM5-2B and granite-4.2-8b, and 262144 for Qwen3-4B-Thinking-2507.
- **Matrix product precision.** keys_values' command line sets `torch.set_float32_matmul_precision('high')`. For a float32 model this alone moves its logits by 0.1 to 0.25 and flips `h2o` decisions; for a half-precision model it is what `--kv_score_kernel tf32` does. The comparison above was run with the PyTorch default.
- **Defaults.** ms-swift's `adam_beta2` is 0.95, its schedule is cosine, and the Hugging Face trainer exempts normalisation weights from weight decay; keys_values' defaults are 0.999, warm-up plus cosine, and weight decay on every parameter.

### Continuing a keys_values run

`scripts/utils/convert_keys_values_checkpoint.py` converts a keys_values training state (`lit_model.pth`, `training_state_optimizer.pth`) into an ms-swift checkpoint for `--resume_from_checkpoint`, and back. Weights and Adam's moments are mapped by name; the round trip is bit-exact.

Full-parameter SFT, 8 steps, float32, batch size 1, the same data order and optimizer settings in both frameworks. "kv 4 + ours 4" is 4 steps of keys_values, conversion, and 4 steps of `swift sft --resume_from_checkpoint`. The numbers are the relative L2 distance of the total weight update:

| Model, policy | kv 4 + ours 4 against kv 8 | kv's own resume against kv 8 | ours 4 + kv 4 against ours 8 | ours' own resume against ours 8 | kv 8 against ours 8 |
|---|---|---|---|---|---|
| Qwen3-0.6B untied, `lastrec` | 7.6e-5 | 6.5e-5 | 4.7e-5 | 2.6e-5 | 6.3e-4 |
| Qwen3-0.6B untied, `h2o` | 1.1e-4 | 9.8e-5 | 1.7e-4 | 1.1e-4 | 1.2e-3 |
| Qwen3-0.6B tied in both, `lastrec` | 4.9e-5 | 4.6e-5 | 1.8e-5 | 8.0e-6 | 6.1e-4 |
| MiniCPM5-2B, `lastrec` | 3.5e-4 | 3.5e-4 | 6.3e-5 | 1.0e-5 | 1.1e-3 |

A run handed over at step 4 ends where the framework it came from would have ended, as closely as that framework resumes its own checkpoint; per-step losses after the hand-over agree with the donor's to 1e-6 (`lastrec`). Two runs that never exchange state are further apart (last column) because Adam turns the float32 rounding of the first steps into steps of full size for entries with a gradient near zero; the cosine between their updates is 1 - 2e-7.

## GRPO

```shell
CUDA_VISIBLE_DEVICES=0 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --dataset <dataset> \
    --reward_funcs <reward> \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --temperature 1.0 --top_k -1 --top_p 1.0 \
    --kv_evict_policy h2o \
    --kv_cache_length 16384 \
    --kv_grace_period 1024
```

Rollouts run in process (`use_vllm` must be false: vLLM's paged cache evicts whole blocks shared by all heads and cannot express these policies). Requests with an identical prompt are read once and the cache is copied to the group. Rollouts must sample from the full softmax; `top_k`, `top_p`, `min_p` and `repetition_penalty` are rejected, because the trainer differentiates the full distribution.

GRPO-specific arguments:

| Argument | Default | Meaning |
|---|---|---|
| `kv_evict_every` | 1 | 1 evicts after every decoded token; a larger value fixes the victims of a block at its first token |
| `kv_max_chunk_size` | off | see above; off, a decoded token evicts the lowest-scoring slot |
| `kv_share_prompt_prefill` | true | read identical prompts once |
| `kv_rollout_batch_size` | 0 | sequences decoded together; 0 decodes all sequences of a rank at once |
| `eviction_replay` | true | apply the eviction record in the training forwards; turn off only for ablations (the trainer is then dense while the samples come from the cache) |
| `eviction_record_source` | `rollout` | `rollout` follows the decisions of the sampling pass; `trainer_chunked` re-reads the sampled sequence in chunks and follows those, which is what keys_values' gradient pass does |
| `reuse_rollout_logps` | false | use the sampling log-probs as old log-probs instead of a no-grad forward (exact under replay with the rollout's record) |
| `replay_audit_interval` | 10 | with `reuse_rollout_logps`, still run the old-log-prob forward every this many generations |
| `replay_gap_floor` | None | noise floor of the mean absolute log-prob gap; above 2 times the floor truncated importance sampling is turned on, above 10 times the run stops |

Every step logs `replay/logp_abs_gap`, `replay/logp_max_gap` and `replay/kl`: the distance between the trainer's log-probs at the rollout weights and the sampling log-probs. Under replay with the rollout's record it should sit at the numerical noise floor of the model (about 1e-2 in bfloat16, 1e-6 to 1e-5 in float32); with `eviction_record_source trainer_chunked` a larger gap is expected by design.

## Throughput on one node

Measured with `swift sft` and `swift rlhf` in the image built from `docker/Dockerfile`, on 8 H200 (144 GB each) and 192 cores: bfloat16, full-parameter training, gradient checkpointing, one rank per GPU. The data are rows of the long-context subset of UltraData-RL, grouped by length. A step is one optimizer step of the whole node.

### Supervised fine-tuning

| Model | Tokens per sequence | Cache | Sequences per step | Seconds per step | Tokens per second | Sequences per hour | GPU memory |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 22k) | none (dense) | 8 x 4 | 16.0 | 44.5k | 7200 | 62 GiB |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 22k) | `lastrec`, K = 8192 | 8 x 4 | 18.8 | 37.9k | 6144 | 66 GiB |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 22k) | `h2o`, K = 8192 | 8 x 4 | 26.2 | 27.1k | 4389 | 66 GiB |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 41k) | none (dense) | 8 x 2 | 24.2 | 26.7k | 2375 | 61 GiB |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 41k) | `lastrec`, K = 16384 | 8 x 2 | 25.2 | 25.7k | 2281 | 68 GiB |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 41k) | `h2o`, K = 16384 | 8 x 2 | 33.8 | 19.2k | 1707 | 68 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 85k) | none (dense) | 8 x 1 | 67.0 | 10.2k | 430 | 65 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 85k) | `lastrec`, K = 16384 | 8 x 1 | 39.2 | 17.4k | 734 | 74 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 85k) | `h2o`, K = 16384 | 8 x 1 | 55.8 | 12.2k | 517 | 74 GiB |
| MiniCPM5-2B | 32k-64k (mean 39k) | `h2o`, K = 16384 | 8 x 2 | 22.5 | 27.8k | 2560 | 45 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 76k) | `h2o`, K = 16384 | 1 over 8 GPUs (Ulysses) | 12.8 | 5.9k | 282 | 56 GiB |

Above about 64k tokens training through the cache is faster than dense training: the attention of a token covers at most `K` cached tokens plus its chunk instead of the whole prefix. Below that the eviction decisions cost more than the shorter attention saves; `lastrec` takes no scores and is close to dense.

Settings that matter:

- Several sequences per GPU: `--padding_free true` (with `--attn_impl flash_attn`). Each sequence is then attended to in its own chunks and nothing is spent on padding. With a padded batch ms-swift also keeps the logits of a suffix as long as the longest row minus the shortest prompt, which for long sequences of different lengths is tens of GiB.
- When many tokens carry loss (multi-turn data, long responses), add `--use_liger_kernel true`: the fused loss forms no logits tensor, which for a packed row of 128k tokens with half of them labelled would be tens of GiB. It gives the same losses with the cache as without it.
- Tokenise once: `swift export --to_cached_dataset true --dataset_num_proc 96` processes 12 rows of 64k to 128k tokens per second (1.1M tokens per second), and `--cached_dataset` reads the result.
- One sequence that does not fit one GPU can be spread over the GPUs with `--sequence_parallel_size`; a sequence of 64k to 128k tokens fits one GPU (74 GiB with Qwen3-4B, `K` = 16384).

### Supervised fine-tuning on OctoLong

`iNeil77/OctoLong-SFT-Swift` has 3.65M rows and 10.1B tokens. 94% of the rows are under 8k tokens and 22% of the tokens are in rows over 16k; 30% of the rows have several turns and 22% carry tool definitions. Measured with `--packing true --max_length 131072 --per_device_train_batch_size 1 --use_liger_kernel true --attn_impl flash_attn` (rows packed into bins of up to 131072 tokens, one bin per GPU and step), Qwen3-4B and `K` = 16384:

| Rows | Cache | Tokens per step (8 GPUs) | Seconds per step | Tokens per second | GPU memory |
|---|---|---|---|---|---|
| random sample of the dataset | none (dense) | 1024k | 25.8 | 39.7k | 70 GiB |
| random sample of the dataset | `lastrec`, K = 16384 | 1024k | 27.0 | 37.9k | 79 GiB |
| random sample of the dataset | `h2o`, K = 16384 | 1024k | 35.0 | 29.3k | 79 GiB |
| rows of 32k to 64k tokens | `h2o`, K = 16384 | 929k | 45.0 | 20.7k | 79 GiB |
| rows of 64k to 128k tokens | `h2o`, K = 16384 | 720k | 48.4 | 14.9k | 77 GiB |
| rows of 64k to 128k tokens | none (dense) | 720k | 53.6 | 13.4k | 66 GiB |
| rows under 8k tokens | none (dense) | 994k | 10.2 | 97.5k | 70 GiB |
| rows under 8k tokens | `h2o`, K = 16384 | 994k | 13.2 | 75.3k | 75 GiB |

A sequence under 16384 tokens is not evicted from and gets the attention of the dense model, so on the dataset's own mix the cache costs 5% (`lastrec`) to 36% (`h2o`) over dense, and on the longest rows `h2o` is faster than dense. At these rates one pass over the dataset takes 71 hours dense, 74 hours with `lastrec` and 96 hours with `h2o`.

### GRPO

One optimizer step is 8 prompts with 8 completions each: `--num_generations 8 --per_device_train_batch_size 1 --gradient_accumulation_steps 8`. Each GPU then generates the 8 completions of one prompt, whose prompt is read into the cache once, and trains on them one at a time. Completions have up to 1024 tokens; the rows with a cache use `--reuse_rollout_logps true`.

| Model | Prompt tokens | Cache | Seconds per optimizer step | Prompts per hour | Completions per hour | GPU memory | Notes |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 21k) | `h2o`, K = 8192 | 145 | 199 | 1589 | 54 GiB | 1 prompt per GPU; completions of 868 tokens |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 40k) | `h2o`, K = 16384 | 251 | 115 | 918 | 68 GiB | 1 prompt per GPU; completions of 1002 tokens |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 21k) | `h2o`, K = 8192 | 294 | 392 | 3135 | 81 GiB | 4 prompts per GPU; completions of 938 tokens; `--beta 0` |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 21k) | none (dense) | 114 | 253 | 2021 | 76 GiB | 1 prompt per GPU; completions of 908 tokens |
| MiniCPM5-2B | 32k-64k (mean 40k) | `h2o`, K = 16384 | 188 | 153 | 1226 | 43 GiB | 1 prompt per GPU; completions of 920 tokens |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 86k) | `h2o`, K = 16384 | 511 | 56 | 451 | 101 GiB | 1 prompt per GPU; completions of 996 tokens |

Where the time of a step goes (prompts of 32k to 64k tokens): generating 1024 tokens takes about 80 s whatever the number of rows (14 to 15 decode steps per second with 8, 16 or 32 rows on a GPU), because a decode step is bound by the Python and kernel-launch overhead of the model and not by the GPU; every completion then costs one forward and one backward pass over prompt and completion. The ranks wait for each other at every pass, so a step lasts as long as its longest prompt: group prompts of similar length.

Settings that matter:

- `--reuse_rollout_logps true` uses the sampling log-probs as the old log-probs, which under replay they are, and saves one forward pass per completion.
- `--beta 0` drops the KL term to the reference model and with it another forward pass per completion (ms-swift's default is 0.04).
- More prompts per GPU and step (`--gradient_accumulation_steps 32` is 4 prompts per GPU) decode more rows in the same 80 s.
- Importing vLLM switches off the cuDNN backend of `scaled_dot_product_attention` for the process, and every GRPO process imports it. The attention of this module uses that backend for its own chunks whatever the process setting (`swift.kv_evict.attention.USE_CUDNN_SDPA`); without it a GRPO step takes 1.3 times (16k to 32k tokens) to 1.8 times (32k to 64k) as long. cuDNN keeps a plan and about 3.5 MB of host memory for every shape it has seen, so only chunk shapes that repeat are given to it (at most `CUDNN_SHAPE_LIMIT` = 128 of them); a sequence's last, shorter chunk and sequences that fit the cache use the other backends.

## Sequence parallelism

Ulysses is supported for both modes: after the all-to-all, each rank holds the whole sequence for a slice of the heads and applies the eviction rule for those heads. ms-swift uses `gcd(num_key_value_heads, sequence_parallel_size)` ranks for Ulysses and gives the rest to ring attention, which takes no arbitrary mask and is refused. Choose a `sequence_parallel_size` that divides the number of KV heads (8 for Qwen3-4B and granite-4.2-8b, 2 for MiniCPM5-2B).

## What is checked

The tests in `tests/kv_evict` run in the image built from `docker/Dockerfile`; see the comments of step 9b there for the comparison against keys_values.

- The cache layer reproduces the keys_values cache classes slot for slot after every call (22 configurations).
- At the rollout weights, the replayed forward reproduces the sampling log-probs; a dense forward does not.
- The SFT forward takes the decisions, and gives the logits, of reading the sequence chunk by chunk through the cache.
- SFT decisions, logits, gradients and short training runs against keys_values on four models, and runs handed over between the two frameworks (see above; these need a GPU and the reference files and are scripts, not unit tests).
- The gradient equals that of decoding token by token through a bounded cache with the stock attention function.
- Layers recomputed by gradient checkpointing use the decisions of their forward pass.

A model whose attention does not go through the attention registry of `transformers` (`attn_impl` other than `sdpa` or a flash implementation), or that does not pass its keyword arguments down to it, would silently run dense; this is detected after every forward and raises.

## Limitations

- Text-only decoder models with full-attention layers.
- Multi-turn GRPO with replay needs a cache that persists across turns, which is not implemented; it is refused.
- The Liger GRPO loss and the OPSD teacher view run their own forwards and are refused with replay.
- The policies `smart-lastrec`, `qh2o`, `qh2o-vlen`, `h2o-orig` and quantised cache buffers of keys_values are not ported.
