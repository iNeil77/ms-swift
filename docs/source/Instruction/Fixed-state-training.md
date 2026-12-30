# 固定状态训练（可淘汰的 KV 缓存）

ms-swift 支持让模型在**带淘汰的有界 KV 缓存**下训练：每个注意力层对每条序列、每个 KV 头最多保留 `K` 组 key/value，缓存写满后，每个新 token 会覆盖由策略选出的一个槽位。通过这种缓存生成时，显存和解码耗时取决于 `K`，而不取决于上下文长度。策略、打分方式及其参数与 [awslabs/keys_values](https://github.com/awslabs/keys_values) 一致。

监督微调（`swift sft`）和 GRPO（`swift rlhf --rlhf_type grpo`）均已支持，可单独使用，也可与 Ulysses 序列并行一起使用。代码位于 `swift/kv_evict`。

## 训练的是什么

一个 token 被淘汰后，该层该头上所有后续 token 都看不到它。这是注意力掩码的性质：query `q` 可以关注 key `k`，当且仅当 `k` 不在 `q` 之后，且 `q` 早于 `k` 的淘汰时刻。训练前向就是 ms-swift 原有的整序列前向，只是用这条可见性规则替换了因果掩码，因此：

- 损失仍然只计算在 ms-swift 原本训练的 token 上（SFT 的回复 token，GRPO 的 completion token）；
- 梯度是精确的自动微分梯度，并流经整条序列（包括 prompt）；
- 淘汰决策本身是离散的，求梯度时保持固定，与 keys_values 相同。

两种训练模式的区别在于淘汰时刻的来源。

| | 淘汰时刻 | 决策时机 |
|---|---|---|
| SFT | 在训练前向内部由各注意力层自行计算 | 序列按块读入缓存，每 `kv_prefill_chunk_size` 个 token 决策一次（即 keys_values 训练所经过的函数） |
| GRPO | 由 rollout 引擎记录，在训练器中回放 | 读 prompt 时按块决策，之后每生成一个 token 决策一次 |

对 GRPO 而言，这意味着在 rollout 权重下，训练器计算的正是采样时所用的函数：训练器的 log-prob 与采样 log-prob 只相差数值噪声，因此各种重要性采样级别、损失类型、优势估计、KL 项和熵掩码都无需改动。

## 策略

| `--kv_evict_policy` | 被淘汰者 | keys_values 中的类 |
|---|---|---|
| `lastrec` | 固定前缀（`kv_init_grace_tokens` 个 token）之后最早写入的 token | `LastRecentlyInsertedKVCache` |
| `h2o` | 累计注意力最低的 token | `H2OKVCache` |
| `h2o_vlen` | 同 `h2o`，但注意力按 value 向量的范数加权 | `VLengthH2OKVCache` |

SFT 与 GRPO 共用的参数：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `kv_cache_length` | 4096 | `K`，每个注意力层、每条序列、每个 KV 头的槽位数 |
| `kv_grace_period` | 0 | 打分类策略：最近的若干 token 存放在这么多个保留槽位中，不会被淘汰（keys_values 的训练脚本使用 `K / 16`） |
| `kv_keep_initial_fraction` | 0.05 | 打分类策略：缓存被一个块写满后的第一次淘汰还没有分数，从槽位 `int(K * fraction)` 开始淘汰 |
| `kv_normalize_scores` | false | 打分类策略：把分数除以该 token 被多少个 query 看到过 |
| `kv_score_reset` | `as_shipped` | 设置了 grace period 时，keys_values 在新 token 占用 grace 槽位时并不清零该槽位的分数；`reset` 为其文档所述的行为 |
| `kv_init_grace_tokens` | `min(16, max(K // 8, 1))` | `lastrec`：永不淘汰的起始 token 数 |
| `kv_prefill_chunk_size` | 1024 | 序列在第一个块（最多 `K` 个 token）之后按多大的块读入 |
| `kv_max_chunk_size` | SFT：`kv_prefill_chunk_size`；GRPO：关闭 | 打分类策略：对应 keys_values 的 `max_chunk_size`。缓存取出这么多个分数最低的槽位（不按分数排序），并淘汰其中靠前的若干个。分块长度等于该值时，被淘汰的集合不变；分块更短时（序列的最后一个分块、解码出的单个 token），被淘汰的是这些槽位中槽位下标最小的，而不是分数最低的。keys_values 的微调驱动把它设为分块大小；`0` 表示关闭 |
| `kv_score_kernel` | `eager` | 打分类策略：如何计算每个缓存 token 收到的注意力。`eager`：与 keys_values 一样，以 float32 的 logits 显式计算。`tf32`：同样的计算，但 float32 矩阵乘法在 tensor core 上进行（半精度模型），SFT 每步快 1.1 到 1.2 倍。`sdpa`（仅 SFT）：在模型自身的精度下，从带掩码注意力调用中读出。在半精度模型中，`tf32` 和 `sdpa` 对分数接近的槽位排序不同，而一次不同的决策会改变后面各层和各分块看到的内容：使用 `tf32` 时，32k 或 64k token 的序列中有 1.5% 的淘汰决策与 `eager` 不同，128k token 的序列中有 8%；使用 `sdpa` 时，32k 下为 3% |
| `replay_attn_impl` | `gather` | `dense`、`chunked` 或 `gather`：同一掩码注意力的三种实现；`gather` 对每个 query 块只在其可见的 key 上计算 |
| `replay_attn_chunk` | 1024 | `chunked` 与 `gather` 的 query 块大小 |
| `replay_attn_kernel` | `sdpa` | `sdpa`（带掩码的 scaled dot product attention）或 `eager`（显式展开，作为参考实现，较慢） |

## 监督微调

```shell
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --dataset <长上下文数据集> \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --max_length 131072 \
    --kv_evict_policy h2o \
    --kv_cache_length 16384 \
    --kv_grace_period 1024 \
    --kv_prefill_chunk_size 1024
```

batch 中的每条序列都按自己的分块读入，因此一条序列所经过的函数与它和什么一起 padding 或 packing 无关。序列的最后一个 token 只作为预测目标，不读入缓存；keys_values 也是如此，它的输入不包含最后一个 token。设置 `--predict_with_generate true` 时，评测也通过同样的缓存生成。

指标 `kv_evicted_fraction` 表示（层、头、token）条目中在序列结束前被淘汰的比例。

### Packing

`--packing true` 和 `--padding_free true` 的用法与稠密训练相同。一个 packed 行包含多条序列；每条序列通过自己的缓存读入并单独计算注意力，能放进缓存的序列完全不会被淘汰。在 float32 下，两条样本 packing 成的一行与由同样两条样本组成的 padding batch 逐步给出相同的 loss 和梯度范数（`lastrec` 和 `h2o`；`lastrec` 在该行被 Ulysses 拆分到两个 rank 时同样成立）。稠密的 packing 需要 flash attention 实现；使用缓存时，packed 行的注意力由 `swift.kv_evict` 计算，因此不要求 `--attn_impl flash_attn`。GRPO 中样本在训练过程中生成，`--packing` 的作用与 `--padding_free` 相同，即把每个 micro-batch 展平。

### 与 keys_values 的一致性

`tests/kv_evict/golden/check_sft_against_keys_values.py` 把 `swift sft` 的前向、梯度和一小段 AdamW 训练，与 keys_values（提交 `51bb41b`）在同一 checkpoint、同一 token 序列上写出的文件作比较：float32，缓存 512 个槽位，分块 128，序列长 1.5k 到 2.5k token，单张 H200。

| 模型 | `lastrec` 决策 | `h2o` 决策 | 相同决策下的 logits（最大绝对差） | 梯度（相对 L2） | 5 步 AdamW 的 loss | 单步耗时（相对 keys_values） |
|---|---|---|---|---|---|---|
| Qwen3-0.6B（7 种配置，4 条序列） | 完全相同 | 16 条序列中 6 条完全相同；其余 4e5 个淘汰时刻中有 2 到 302 个不同 | 1e-3 | 1e-5 到 2e-4 | 4e-7 到 2e-5 | 快 4.0 到 5.2 倍 |
| SmolLM2-360M | 完全相同 | 完全相同，或 4 个时刻不同 | 2e-4 | 4e-6 到 5e-6 | 1e-7 到 4e-7 | 快 3.6 到 4.0 倍 |
| MiniCPM5-2B | 完全相同 | 完全相同，或 8 个时刻不同 | 1e-3 | 1e-5 到 3e-5 | 6e-7 到 8e-6 | 快 3.1 到 3.6 倍 |
| granite-4.2-8b | 完全相同 | 6e5 和 8e5 个时刻中分别有 8 和 143 个不同 | 3e-2 | 5e-4 到 2e-3 | 未运行 | 快 2.0 到 2.3 倍 |
| Qwen3-0.6B，OctoLong 中 18k 和 23k token 的样本，缓存 4096，分块 1024 | 完全相同 | 4e6 和 5e6 个时刻中分别有 28 和 520 个不同 | 2e-3 | 1e-5 到 2e-5 | 未运行 | 快 2.3 到 2.6 倍 |

峰值显存与 keys_values 相同（开启 gradient checkpointing，即 ms-swift 的默认设置）。`h2o` 决策出现差异时，第一处差异总是两个槽位的分数（取自 keys_values 保存的分数）相对差只有 4e-7 到 4e-6（granite 为 2e-5，它的 float32 前向噪声约为其他模型的 20 倍：两个 float32 实现的稠密 logits 本身就相差 2e-2 到 1e-1）。keys_values 自己在 CPU 和 GPU 上对这样的槽位排序也不同。对 `h2o`，AdamW 一列是在 keys_values 每一步所作决策下得到的；采用 ms-swift 自己的决策时，一次平局翻转会使 loss 变化至多 1e-4（只有 64 个 token 计入 loss 时为 1e-3）。

两个框架之间存在、且在复现训练时需要注意的差别：

- **词嵌入绑定。** keys_values（LitGPT）把输出层和词嵌入作为两个参数，即使模型的 Hugging Face checkpoint 把它们绑定（Qwen3、SmolLM2）。在 keys_values 中做全参数微调会把两者训练成不同的矩阵；从第二步起每步 loss 就与 ms-swift 不同（Qwen3-0.6B 上为 3e-4）。要保持一致，需在模型的 `config.json` 中设置 `"tie_word_embeddings": false`。MiniCPM5 和 Granite 在两个框架中都不绑定。
- **含多条序列的 batch。** keys_values 用 token 0 做 padding，并且没有 attention mask：padding 像普通 token 一样被缓存、被关注、被打分。这里每条序列单独读入。batch size 为 1 时没有差别。
- **超过模型最大长度时的 RoPE。** keys_values 的微调驱动默认使用它的 "dynamic YaRN" 位置编码：在模型的 `max_position_embeddings` 以内与模型自身的 RoPE 相同，超过之后会缩放频率和注意力的缩放系数。ms-swift 在任何长度下都使用模型自身的 RoPE。该上限对 Qwen3-0.6B 为 40960，对 MiniCPM5-2B 和 granite-4.2-8b 为 131072，对 Qwen3-4B-Thinking-2507 为 262144。
- **矩阵乘法精度。** keys_values 的命令行设置了 `torch.set_float32_matmul_precision('high')`。对 float32 模型，仅此一项就使 logits 变化 0.1 到 0.25，并使 `h2o` 决策翻转；对半精度模型，它相当于 `--kv_score_kernel tf32`。上面的比较使用 PyTorch 的默认设置。
- **默认超参数。** ms-swift 的 `adam_beta2` 为 0.95，学习率调度为 cosine，Hugging Face trainer 不对归一化层的权重做 weight decay；keys_values 的默认值为 0.999、warm-up 加 cosine，并对所有参数做 weight decay。

### 接续 keys_values 的训练

`scripts/utils/convert_keys_values_checkpoint.py` 把 keys_values 的训练状态（`lit_model.pth`、`training_state_optimizer.pth`）转换为可用于 `--resume_from_checkpoint` 的 ms-swift checkpoint，也可以反向转换。权重和 Adam 的动量按名称映射；往返转换逐位相同。

全参数 SFT，8 步，float32，batch size 1，两个框架使用相同的数据顺序和优化器设置。"kv 4 + ours 4" 表示 keys_values 训练 4 步、转换、再用 `swift sft --resume_from_checkpoint` 训练 4 步。表中数字是权重总更新量的相对 L2 距离：

| 模型，策略 | kv 4 + ours 4 对比 kv 8 | kv 自身断点续训对比 kv 8 | ours 4 + kv 4 对比 ours 8 | ours 自身断点续训对比 ours 8 | kv 8 对比 ours 8 |
|---|---|---|---|---|---|
| Qwen3-0.6B 不绑定，`lastrec` | 7.6e-5 | 6.5e-5 | 4.7e-5 | 2.6e-5 | 6.3e-4 |
| Qwen3-0.6B 不绑定，`h2o` | 1.1e-4 | 9.8e-5 | 1.7e-4 | 1.1e-4 | 1.2e-3 |
| Qwen3-0.6B 两边都绑定，`lastrec` | 4.9e-5 | 4.6e-5 | 1.8e-5 | 8.0e-6 | 6.1e-4 |
| MiniCPM5-2B，`lastrec` | 3.5e-4 | 3.5e-4 | 6.3e-5 | 1.0e-5 | 1.1e-3 |

在第 4 步交接的训练，最终到达的位置与原框架不间断训练到达的位置一致，其接近程度与该框架从自己的 checkpoint 续训相同；交接之后每步的 loss 与原框架相差 1e-6（`lastrec`）。从不交换状态的两次训练相距更远（最后一列），因为对梯度接近零的元素，Adam 会把最初几步的 float32 舍入误差放大为整步的更新；两者更新量的余弦为 1 - 2e-7。

## GRPO

```shell
CUDA_VISIBLE_DEVICES=0 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen3-4B-Thinking-2507 \
    --dataset <数据集> \
    --reward_funcs <奖励函数> \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --temperature 1.0 --top_k -1 --top_p 1.0 \
    --kv_evict_policy h2o \
    --kv_cache_length 16384 \
    --kv_grace_period 1024
```

Rollout 在进程内进行（`use_vllm` 必须为 false：vLLM 的分页缓存按块淘汰，且同一层的所有头共享，无法表达这些策略）。prompt 相同的请求只读入一次，然后把缓存复制给整个组。Rollout 必须从完整的 softmax 采样；`top_k`、`top_p`、`min_p` 和 `repetition_penalty` 会被拒绝，因为训练器求导的是完整分布。

GRPO 专用参数：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `kv_evict_every` | 1 | 1 表示每解码一个 token 淘汰一次；更大的值表示在一个块的第一个 token 处确定该块的全部被淘汰者 |
| `kv_max_chunk_size` | 关闭 | 见上文；关闭时，每解码一个 token 淘汰分数最低的槽位 |
| `kv_share_prompt_prefill` | true | 相同的 prompt 只读入一次 |
| `kv_rollout_batch_size` | 0 | 一起解码的序列数；0 表示一个 rank 上的所有序列一起解码 |
| `eviction_replay` | true | 在训练前向中应用淘汰记录；仅消融实验时关闭（此时训练器是稠密的，而样本来自缓存） |
| `eviction_record_source` | `rollout` | `rollout` 跟随采样时的决策；`trainer_chunked` 把采样得到的序列按块重读一遍并跟随这次的决策，即 keys_values 梯度计算的做法 |
| `reuse_rollout_logps` | false | 用采样 log-prob 作为 old log-prob，省去一次无梯度前向（在使用 rollout 记录回放时是精确的） |
| `replay_audit_interval` | 10 | 开启 `reuse_rollout_logps` 时，仍每隔这么多次生成运行一次 old log-prob 前向 |
| `replay_gap_floor` | None | log-prob 平均绝对差的噪声底；超过 2 倍时开启截断重要性采样，超过 10 倍时终止训练 |

每一步都会记录 `replay/logp_abs_gap`、`replay/logp_max_gap` 和 `replay/kl`：训练器在 rollout 权重下的 log-prob 与采样 log-prob 之间的差距。使用 rollout 记录回放时，它应处于模型的数值噪声底（bfloat16 下约 1e-2，float32 下约 1e-6 到 1e-5）；使用 `eviction_record_source trainer_chunked` 时，差距更大是预期行为。

## 单节点吞吐

在由 `docker/Dockerfile` 构建的镜像中用 `swift sft` 和 `swift rlhf` 测得，8 张 H200（每张 144 GB）、192 核：bfloat16，全参数训练，开启 gradient checkpointing，每张 GPU 一个 rank。数据为 UltraData-RL 长上下文子集按长度分组后的样本。一步指整个节点的一个优化步。

### 监督微调

| 模型 | 每条序列 token 数 | 缓存 | 每步序列数 | 每步秒数 | 每秒 token 数 | 每小时序列数 | 单卡显存 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 22k) | 无（稠密） | 8 x 4 | 16.0 | 44.5k | 7200 | 62 GiB |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 22k) | `lastrec`, K = 8192 | 8 x 4 | 18.8 | 37.9k | 6144 | 66 GiB |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 22k) | `h2o`, K = 8192 | 8 x 4 | 26.2 | 27.1k | 4389 | 66 GiB |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 41k) | 无（稠密） | 8 x 2 | 24.2 | 26.7k | 2375 | 61 GiB |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 41k) | `lastrec`, K = 16384 | 8 x 2 | 25.2 | 25.7k | 2281 | 68 GiB |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 41k) | `h2o`, K = 16384 | 8 x 2 | 33.8 | 19.2k | 1707 | 68 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 85k) | 无（稠密） | 8 x 1 | 67.0 | 10.2k | 430 | 65 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 85k) | `lastrec`, K = 16384 | 8 x 1 | 39.2 | 17.4k | 734 | 74 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 85k) | `h2o`, K = 16384 | 8 x 1 | 55.8 | 12.2k | 517 | 74 GiB |
| MiniCPM5-2B | 32k-64k (mean 39k) | `h2o`, K = 16384 | 8 x 2 | 22.5 | 27.8k | 2560 | 45 GiB |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 76k) | `h2o`, K = 16384 | 1（Ulysses，跨 8 卡） | 12.8 | 5.9k | 282 | 56 GiB |

约 64k token 以上时，通过缓存训练比稠密训练更快：每个 token 的注意力至多覆盖 `K` 个缓存 token 加上它所在的分块，而不是整个前缀。低于这个长度时，做淘汰决策的开销超过注意力变短带来的节省；`lastrec` 不需要打分，与稠密训练接近。

值得注意的设置：

- 每张 GPU 放多条序列时使用 `--padding_free true`（配合 `--attn_impl flash_attn`）。这样每条序列按自己的分块计算注意力，也不会在 padding 上浪费计算。使用 padding 的 batch 时，ms-swift 还会保留一段后缀的 logits，其长度为最长的一行减去最短的 prompt，对长短不一的长序列来说会占用几十 GiB。
- 当很多 token 计入 loss 时（多轮数据、较长的回复），加上 `--use_liger_kernel true`：融合的 loss 不会生成 logits 张量；对于一个 128k token、其中一半带标签的 packed 行，该张量会有几十 GiB。使用缓存时它给出的 loss 与不使用时相同。
- 只做一次分词：`swift export --to_cached_dataset true --dataset_num_proc 96` 每秒处理 12 条 64k 到 128k token 的样本（每秒 110 万 token），之后用 `--cached_dataset` 读取。
- 单张 GPU 放不下的序列可以用 `--sequence_parallel_size` 分摊到多张 GPU 上；64k 到 128k token 的序列可以放进一张 GPU（Qwen3-4B，`K` = 16384 时为 74 GiB）。

### 在 OctoLong 上的监督微调

`iNeil77/OctoLong-SFT-Swift` 有 365 万条样本、101 亿 token。94% 的样本不足 8k token，22% 的 token 位于超过 16k 的样本中；30% 的样本为多轮对话，22% 带有工具定义。测量时使用 `--packing true --max_length 131072 --per_device_train_batch_size 1 --use_liger_kernel true --attn_impl flash_attn`（样本被 packing 成至多 131072 token 的行，每步每张 GPU 一行），模型为 Qwen3-4B，`K` = 16384：

| 数据 | 缓存 | 每步 token 数（8 张 GPU） | 每步秒数 | 每秒 token 数 | 单卡显存 |
|---|---|---|---|---|---|
| 数据集的随机样本 | 无（稠密） | 1024k | 25.8 | 39.7k | 70 GiB |
| 数据集的随机样本 | `lastrec`, K = 16384 | 1024k | 27.0 | 37.9k | 79 GiB |
| 数据集的随机样本 | `h2o`, K = 16384 | 1024k | 35.0 | 29.3k | 79 GiB |
| 32k 到 64k token 的样本 | `h2o`, K = 16384 | 929k | 45.0 | 20.7k | 79 GiB |
| 64k 到 128k token 的样本 | `h2o`, K = 16384 | 720k | 48.4 | 14.9k | 77 GiB |
| 64k 到 128k token 的样本 | 无（稠密） | 720k | 53.6 | 13.4k | 66 GiB |
| 8k token 以下的样本 | 无（稠密） | 994k | 10.2 | 97.5k | 70 GiB |
| 8k token 以下的样本 | `h2o`, K = 16384 | 994k | 13.2 | 75.3k | 75 GiB |

不足 16384 token 的序列不会被淘汰，其注意力与稠密模型相同，因此在数据集自身的长度分布上，缓存比稠密训练多花 5%（`lastrec`）到 36%（`h2o`）的时间，而在最长的样本上 `h2o` 比稠密训练更快。按这样的速度，遍历数据集一遍，稠密训练需要 71 小时，`lastrec` 需要 74 小时，`h2o` 需要 96 小时。

### GRPO

一个优化步包含 8 个 prompt，每个 prompt 8 条补全：`--num_generations 8 --per_device_train_batch_size 1 --gradient_accumulation_steps 8`。这样每张 GPU 为一个 prompt 生成 8 条补全（prompt 只读入缓存一次），然后逐条训练。补全最长 1024 个 token；使用缓存的各行都设置了 `--reuse_rollout_logps true`。

| 模型 | 提示 token 数 | 缓存 | 每个优化步秒数 | 每小时提示数 | 每小时补全数 | 单卡显存 | 备注 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 21k) | `h2o`, K = 8192 | 145 | 199 | 1589 | 54 GiB | 每张 GPU 1 个 prompt; 补全长度 868 token |
| Qwen3-4B-Thinking-2507 | 32k-64k (mean 40k) | `h2o`, K = 16384 | 251 | 115 | 918 | 68 GiB | 每张 GPU 1 个 prompt; 补全长度 1002 token |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 21k) | `h2o`, K = 8192 | 294 | 392 | 3135 | 81 GiB | 每张 GPU 4 个 prompt; 补全长度 938 token; `--beta 0` |
| Qwen3-4B-Thinking-2507 | 16k-32k (mean 21k) | 无（稠密） | 114 | 253 | 2021 | 76 GiB | 每张 GPU 1 个 prompt; 补全长度 908 token |
| MiniCPM5-2B | 32k-64k (mean 40k) | `h2o`, K = 16384 | 188 | 153 | 1226 | 43 GiB | 每张 GPU 1 个 prompt; 补全长度 920 token |
| Qwen3-4B-Thinking-2507 | 64k-128k (mean 86k) | `h2o`, K = 16384 | 511 | 56 | 451 | 101 GiB | 每张 GPU 1 个 prompt; 补全长度 996 token |

一步的时间花在哪里（prompt 为 32k 到 64k token）：生成 1024 个 token 约需 80 秒，与行数基本无关（单张 GPU 上 8、16 或 32 行时均为每秒 14 到 15 个解码步），因为一个解码步受限于模型的 Python 和算子启动开销，而不是 GPU；之后每条补全需要对 prompt 加补全做一次前向和一次反向。各 rank 在每次前向/反向时互相等待，因此一步的时长取决于其中最长的 prompt：应把长度相近的 prompt 放在一起。

值得注意的设置：

- `--reuse_rollout_logps true` 把采样时的 log-prob 用作旧 log-prob（在重放下两者相同），每条补全可省去一次前向。
- `--beta 0` 去掉相对参考模型的 KL 项，每条补全又可省去一次前向（ms-swift 的默认值为 0.04）。
- 每步每张 GPU 放更多 prompt（`--gradient_accumulation_steps 32` 即每张 GPU 4 个 prompt），可以在同样的 80 秒内解码更多行。
- 导入 vLLM 会在进程范围内关闭 `scaled_dot_product_attention` 的 cuDNN 后端，而每个 GRPO 进程都会导入它。本模块的注意力对自己的分块始终使用该后端，不受进程设置影响（`swift.kv_evict.attention.USE_CUDNN_SDPA`）；否则一个 GRPO 步的耗时为原来的 1.3 倍（16k 到 32k token）到 1.8 倍（32k 到 64k）。cuDNN 会为它见过的每一种形状保留一个 plan 和约 3.5 MB 的主机内存，因此只有会重复出现的分块形状才交给它（最多 `CUDNN_SHAPE_LIMIT` = 128 种）；序列最后较短的分块以及能放进缓存的序列使用其他后端。

## 序列并行

两种模式都支持 Ulysses：all-to-all 之后，每个 rank 持有整条序列的一部分头，并对这些头应用淘汰规则。ms-swift 把 `gcd(num_key_value_heads, sequence_parallel_size)` 个 rank 用于 Ulysses，其余交给 ring attention；后者不接受任意掩码，因此会被拒绝。请选择能整除 KV 头数的 `sequence_parallel_size`（Qwen3-4B 与 granite-4.2-8b 为 8，MiniCPM5-2B 为 2）。

## 验证内容

`tests/kv_evict` 中的测试在由 `docker/Dockerfile` 构建的镜像中运行；与 keys_values 的对比方法见其中第 9b 步的注释。

- 缓存层在每次调用后都与 keys_values 的缓存类逐槽位一致（22 种配置）。
- 在 rollout 权重下，回放前向复现了采样 log-prob；稠密前向则不能。
- SFT 前向做出的决策和得到的 logits，与把序列按块逐块读入缓存的结果一致。
- 在四个模型上，SFT 的决策、logits、梯度和短程训练与 keys_values 的比较，以及在两个框架之间交接的训练（见上文；这些需要 GPU 和参考文件，是脚本而非单元测试）。
- 梯度与使用原生注意力函数、逐 token 通过有界缓存解码所得的梯度一致。
- 被梯度检查点重算的层使用其前向时的决策。

如果模型的注意力不经过 `transformers` 的注意力注册表（`attn_impl` 不是 `sdpa` 或 flash 实现），或没有把关键字参数传递到注意力函数，它就会悄悄地按稠密方式运行；每次前向之后都会检查这一点并报错。

## 限制

- 仅支持纯文本、全注意力层的 decoder 模型。
- 带回放的多轮 GRPO 需要跨轮保留的缓存，尚未实现，会被拒绝。
- Liger GRPO 损失与 OPSD 教师视图会运行各自的前向，在回放下会被拒绝。
- keys_values 的 `smart-lastrec`、`qh2o`、`qh2o-vlen`、`h2o-orig` 策略以及量化缓存尚未移植。
