# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fixed-state rollouts: a bounded, evicting KV cache and the replay of its decisions in training.

- :class:`EvictionConfig`: the cache and policy parameters.
- :class:`EvictingCache`: the ``transformers`` cache with K slots per attention layer.
- :class:`EvictingGenerator`: chunked prefill and decode through that cache, recording eviction times.
- :class:`EvictionRecord` / :class:`ReplayBatch`: the times of one sequence and of a collated batch.
- :func:`replay_attention`: full-sequence attention that reproduces what the rollout saw.
- :class:`ChunkedEviction`: eviction decided inside the training forward, for SFT through the cache.
"""
from .attention import (attend, attend_sdpa, chunk_slot_weights, dummy_attention_mask, install, replay_attention,
                        rollout_attention, sequence_attention, slot_weights)
from .cache import EvictingCache, EvictingLayer
from .chunked import ChunkedEviction, chunked_record, slot_weights_sdpa
from .config import KV_EVICT_KEY, NEVER, POLICIES, EvictionConfig
from .generator import EvictingGenerator, GenerationResult
from .record import (EvictionRecord, EvictionRecordMismatch, ReplayBatch, build_replay_batch, hash_tokens, record_stats,
                     sequence_spans)
