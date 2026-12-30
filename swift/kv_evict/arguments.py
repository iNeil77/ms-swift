# Copyright (c) ModelScope Contributors. All rights reserved.
"""Command-line arguments of the evicting KV cache that training (SFT and RL) shares."""
from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class KVEvictArgumentsMixin:
    """Arguments of the bounded, evicting KV cache (the policies of `awslabs/keys_values`).

    With a policy set, the model is trained through a cache of ``kv_cache_length`` slots per attention layer,
    sequence and KV head:

    - SFT: every training sequence is read in chunks; each chunk first overwrites the slots the policy picks
      and then attends over what is left. The eviction decisions are taken inside the training forward and held
      fixed for the gradient, which flows through the whole sequence.
    - GRPO: rollouts are generated through the cache and the training forward replays their eviction
      decisions (see ``RolloutTrainerArgumentsMixin``).

    Args:
        kv_evict_policy (Literal['none', 'lastrec', 'h2o', 'h2o_vlen']): Eviction policy. `none` trains the
            dense model. `lastrec` evicts the oldest token after a pinned prefix, `h2o` the token with the
            lowest accumulated attention, `h2o_vlen` weights that attention by the norm of the value vectors.
            Defaults to 'none'.
        kv_cache_length (int): Number of cache slots K. Defaults to 4096.
        kv_grace_period (int): Score policies only. The most recent tokens are held in this many reserved slots
            and cannot be evicted. keys_values' drivers use K / 16. Defaults to 0.
        kv_keep_initial_fraction (float): Score policies only. The first eviction after a chunk that fills the
            cache has no scores yet and evicts slots starting at `int(K * fraction)`. Defaults to 0.05.
        kv_normalize_scores (bool): Score policies only. Divide accumulated scores by the number of queries a
            token has been exposed to. Defaults to False.
        kv_score_reset (Literal['as_shipped', 'reset']): With a grace period, keys_values does not reset the
            score of a grace slot when a new token takes it. `as_shipped` reproduces that, `reset` is the
            documented behaviour. Defaults to 'as_shipped'.
        kv_init_grace_tokens (Optional[int]): `lastrec` only. This many initial tokens are never evicted.
            Defaults to `min(16, max(K // 8, 1))`.
        kv_prefill_chunk_size (int): Length of the chunks a sequence is read in after the first chunk, which
            takes up to K tokens (keys_values `chunk_size`). Eviction decisions are taken once per chunk.
            Defaults to 1024.
        kv_max_chunk_size (Optional[int]): Score policies only; keys_values `max_chunk_size`. With a value, the
            cache takes that many lowest-scoring slots without ordering them by score and evicts the first
            ones. For a chunk of that length the result is the same; for a shorter chunk (the last one of a
            sequence, or a decoded token) the victims are the lowest slot indices among those slots rather than
            the lowest scores. keys_values' fine-tuning driver sets it to its chunk size, so the default (None)
            is `kv_prefill_chunk_size` for SFT and off for GRPO; 0 turns it off. Ignored above K // 2, as in
            keys_values. Defaults to None.
        replay_attn_impl (Literal['dense', 'chunked', 'gather']): Implementation of the attention under fixed
            eviction decisions. `dense` builds one mask over the sequence, `chunked` works one query chunk at a
            time, `gather` also restricts each chunk to the keys visible to it. All three compute the same
            function. Defaults to 'gather'.
        replay_attn_chunk (int): Query chunk of `chunked` and `gather`. Defaults to 1024.
        replay_attn_kernel (Literal['sdpa', 'eager']): `sdpa` uses masked scaled dot product attention; `eager`
            writes the attention out (several times slower and much more memory; the reference).
            Defaults to 'sdpa'.
        kv_score_kernel (Literal['eager', 'tf32', 'sdpa']): Score policies only. How the attention each cached
            token receives is obtained. `eager` writes the attention out with float32 logits, as keys_values
            does; it is the reference. `tf32` does the same with the float32 matrix product on tensor cores
            (half-precision models on a GPU; what keys_values' command line gets from
            `set_float32_matmul_precision('high')`): 1.1 to 1.2 times faster per SFT step, and exact enough for the
            logits, but in a half-precision model its rounding ranks nearly tied slots differently: 1.5% of the
            eviction decisions of a 32k-token sequence and 8% of a 128k-token sequence then differ from `eager`.
            `sdpa` (SFT only) reads the weights off the gradient of a masked scaled dot product attention call
            in the model's dtype: the same scores in float32, 3 significant digits in half precision, where
            about 3% of the decisions differ.
            Defaults to 'eager'.
    """
    kv_evict_policy: Literal['none', 'lastrec', 'h2o', 'h2o_vlen'] = 'none'
    kv_cache_length: int = 4096
    kv_grace_period: int = 0
    kv_keep_initial_fraction: float = 0.05
    kv_normalize_scores: bool = False
    kv_score_reset: Literal['as_shipped', 'reset'] = 'as_shipped'
    kv_init_grace_tokens: Optional[int] = None
    kv_prefill_chunk_size: int = 1024
    kv_max_chunk_size: Optional[int] = None
    replay_attn_impl: Literal['dense', 'chunked', 'gather'] = 'gather'
    replay_attn_chunk: int = 1024
    replay_attn_kernel: Literal['sdpa', 'eager'] = 'sdpa'
    kv_score_kernel: Literal['eager', 'tf32', 'sdpa'] = 'eager'

    @property
    def kv_evict_enabled(self) -> bool:
        return (self.kv_evict_policy or 'none') != 'none'

    def get_eviction_config(self, supervised: bool = False):
        """The `swift.kv_evict.EvictionConfig` of these arguments, or None if no policy is set.

        Args:
            supervised: The configuration of supervised fine-tuning, where an unset `kv_max_chunk_size` is the
                chunk size (what keys_values' fine-tuning driver passes to its caches).
        """
        if not self.kv_evict_enabled:
            return None
        from swift.kv_evict import EvictionConfig
        max_chunk_size = self.kv_max_chunk_size
        if max_chunk_size is None:
            max_chunk_size = self.kv_prefill_chunk_size if supervised else None
        elif max_chunk_size <= 0:
            max_chunk_size = None
        if max_chunk_size is not None and self.kv_evict_policy == 'lastrec':
            max_chunk_size = None
        return EvictionConfig(
            policy=self.kv_evict_policy,
            cache_length=self.kv_cache_length,
            grace_period=self.kv_grace_period,
            keep_initial_fraction=self.kv_keep_initial_fraction,
            normalize_scores=self.kv_normalize_scores,
            score_reset=self.kv_score_reset,
            init_grace_tokens=self.kv_init_grace_tokens,
            prefill_chunk_size=self.kv_prefill_chunk_size,
            evict_every=getattr(self, 'kv_evict_every', 1),
            max_chunk_size=max_chunk_size,
            tf32_scores=self.kv_score_kernel == 'tf32')

    def get_replay_kwargs(self) -> dict:
        return {'impl': self.replay_attn_impl, 'chunk': self.replay_attn_chunk, 'kernel': self.replay_attn_kernel}

    def _check_kv_evict_common(self):
        if not self.kv_evict_enabled:
            return
        self.get_eviction_config()  # validates the cache parameters
        if self.replay_attn_chunk <= 0:
            raise ValueError(f'replay_attn_chunk must be positive, got {self.replay_attn_chunk}')
