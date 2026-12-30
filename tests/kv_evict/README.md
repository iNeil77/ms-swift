# Tests of the evicting KV cache (`swift/kv_evict`)

Run them in the image built from `docker/Dockerfile`, with the checkout mounted over `/opt/ms-swift`:

```shell
docker run --rm --gpus all -v $PWD:/opt/ms-swift -w /opt/ms-swift <image> \
    python -m pytest tests/kv_evict
```

| File | What it checks |
|---|---|
| `test_policies.py` | Cache mechanics and eviction policies without a model: against files written by the keys_values cache classes, against a loop-based float64 implementation (which also covers the `reset` score mode keys_values has no counterpart for), attention outputs and per-slot weights against float64, determinism, CPU/GPU agreement, batching of rows. |
| `test_replay.py` | Rollouts through the cache on small random Qwen3 / Llama / Granite models and their replay in a full-sequence forward: log-probs, the three attention implementations and both kernels, gradients with and without gradient checkpointing, the gradient against a token-by-token bounded-cache recurrence, padded and packed batches, records that do not match their tokens, layers that ignore the record. |
| `test_sft.py` | Supervised training through the cache: decisions and logits against reading the sequence chunk by chunk, the final token that is not read, keys_values' `max_chunk_size` victim order, gradients against the recurrence, both gradient-checkpointing modes, independence of the batch layout, head subsets as under Ulysses, the score kernels. |

## Comparison against keys_values

### Cache classes (part of the unit tests)

Part of `test_policies.py` needs reference files produced by keys_values itself. The image carries keys_values in a
separate environment (`/opt/kv-venv`, see step 9b of the Dockerfile). Inside the container:

```shell
env LD_LIBRARY_PATH= CUDA_VISIBLE_DEVICES= /opt/kv-venv/bin/python \
    tests/kv_evict/golden/make_keys_values_golden.py /tmp/golden
KV_EVICT_GOLDEN_DIR=/tmp/golden python -m pytest tests/kv_evict
```

Without `KV_EVICT_GOLDEN_DIR` those tests are skipped.

### Supervised training on a real checkpoint (script, needs a GPU)

`golden/check_sft_against_keys_values.py GOLDEN_DIR --model <Hugging Face id>` compares the forward, the gradient
and a short AdamW run of `swift sft`'s code path with files keys_values wrote for the same checkpoint and token
sequences in float32: logits at every position, eviction times of every layer and head, score buffers, gradients
under Hugging Face parameter names, per-step losses and decisions of 5 optimizer steps, timings. Every sequence
is checked under the decisions keys_values recorded (agreement to float32 rounding is required) and with the
decisions taken here (equal except where two scores are tied in float32, which the script verifies on the scores
keys_values stored).

The reference files are large (17 GB per configuration for a 0.6B model: they hold the logits and all
gradients) and are produced outside this repository, by a script that drives keys_values'
`LongContextGradientModel` with the statements of its fine-tuning driver. Verified with files for Qwen3-0.6B
(7 cache configurations), SmolLM2-360M, MiniCPM5-2B and granite-4.2-8b. Granite's float32 forward is about 20
times noisier than the others' and needs `--logit-tol 0.15 --loss-tol 5e-5 --grad-tol 5e-3 --tie-tol 1e-4`.

### Runs handed over between the two frameworks

`scripts/utils/convert_keys_values_checkpoint.py` converts a keys_values training state into an ms-swift
checkpoint and back, with Adam's moments. Its `diff` command measures how far two checkpoints of either kind are
apart. See `docs/source_en/Instruction/Fixed-state-training.md` for the hand-over experiment (4 steps in one
framework, 4 in the other, against 8 uninterrupted steps).
