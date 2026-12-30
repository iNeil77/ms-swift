# Copyright (c) ModelScope Contributors. All rights reserved.
"""Configuration of the bounded, evicting KV cache used for fixed-state rollouts.

The policies and their parameters follow ``awslabs/keys_values`` (commit ``51bb41b``). Names of the
keys_values classes are given next to each policy.
"""
from dataclasses import dataclass, field
from typing import Optional

# keys_values: ``DEFAULT_KEEP_INITIAL_FRACTION`` (kvcache/attn_weights.py)
DEFAULT_KEEP_INITIAL_FRACTION = 0.05
# keys_values: ``DEFAULT_INIT_GRACE_TOKENS`` (kvcache/basics.py)
DEFAULT_INIT_GRACE_TOKENS = 16

#: Policies that rank slots by accumulated attention weight (``AttnWeightsKVCache`` subclasses).
SCORE_POLICIES = ('h2o', 'h2o_vlen')
#: All policies of the port. ``none`` keeps the stock engine.
POLICIES = ('lastrec', ) + SCORE_POLICIES

#: Sentinel eviction time: the token was never evicted.
NEVER = 2**31 - 1

#: Reserved model-forward keyword that carries the rollout cache or the replay record down to the
#: attention function. It is captured by gradient checkpointing with the other layer kwargs, so a
#: layer recomputed in the backward pass sees the same state as in the forward pass.
KV_EVICT_KEY = 'kv_evict'


@dataclass
class EvictionConfig:
    """Parameters of one evicting cache (shared by all attention layers).

    Args:
        policy: ``lastrec`` (``LastRecentlyInsertedKVCache``), ``h2o`` (``H2OKVCache``) or ``h2o_vlen``
            (``VLengthH2OKVCache``).
        cache_length: K, the number of slots per attention layer, sequence and KV head.
        grace_period: Score policies only. The most recent ``grace_period`` tokens are held in a ring of
            reserved slots and cannot be evicted.
        keep_initial_fraction: Score policies only. The first eviction after a prefill that fills the cache
            has no scores to go by; it evicts slots starting at ``int(K * keep_initial_fraction)``.
        normalize_scores: Score policies only. Divide the accumulated score by the number of query positions
            the token has been exposed to.
        score_reset: ``as_shipped`` reproduces keys_values, where a grace slot's score is not reset when a new
            token overwrites it (``attn_weights.py:739`` fills a copy). ``reset`` is the documented behaviour.
        init_grace_tokens: ``lastrec`` only. The first tokens stay in the cache forever. ``None`` gives the
            keys_values default ``min(16, max(K // 8, 1))``.
        prefill_chunk_size: Length of the prompt chunks after the first one (the first chunk is ``min(K, P)``).
        evict_every: 1 evicts after every decoded token (keys_values). Larger values fix the victims of a
            block at its first token and overwrite them one per token.
        max_chunk_size: Score policies only; keys_values ``max_chunk_size``, which its fine-tuning driver sets
            to its chunk size. ``None`` ranks all slots and evicts the lowest scores. With a value, the cache
            takes the ``max_chunk_size`` lowest-scoring slots without ordering them by score and evicts the
            first ones of that list. For a chunk of ``max_chunk_size`` tokens that is the same set. For a
            shorter chunk (the last one of a sequence, or a decoded token) it is the lowest *slot indices* among
            the ``max_chunk_size`` lowest-scoring slots: the order ``torch.topk(sorted=False)`` returns on
            CUDA, reproduced here on every device. As in keys_values, a value above ``K // 2`` is ignored, and
            no chunk after the first may be longer than it.
        tf32_scores: Half-precision models on a GPU only. Compute the float32 attention logits that feed the
            scores on tensor cores (TF32). Faster, with attention weights that are less exact than those of the
            plain float32 matmul, which is enough to rank nearly tied slots differently.
    """
    policy: str = 'h2o'
    cache_length: int = 4096
    grace_period: int = 0
    keep_initial_fraction: float = DEFAULT_KEEP_INITIAL_FRACTION
    normalize_scores: bool = False
    score_reset: str = 'as_shipped'
    init_grace_tokens: Optional[int] = None
    prefill_chunk_size: int = 1024
    evict_every: int = 1
    max_chunk_size: Optional[int] = None
    tf32_scores: bool = False
    # Upper bound, in bytes, of the float32 attention-probability block built at once by the attention kernel.
    attn_block_bytes: int = field(default=2 * 2**30, repr=False)

    def __post_init__(self):
        self.policy = self.policy.replace('-', '_')
        if self.policy not in POLICIES:
            raise ValueError(f'kv_evict_policy must be one of {POLICIES}, got {self.policy!r}')
        if self.cache_length <= 0:
            raise ValueError(f'kv_cache_length must be positive, got {self.cache_length}')
        if self.score_reset not in ('as_shipped', 'reset'):
            raise ValueError(f"kv_score_reset must be 'as_shipped' or 'reset', got {self.score_reset!r}")
        if self.policy == 'lastrec':
            if self.init_grace_tokens is None:
                self.init_grace_tokens = min(DEFAULT_INIT_GRACE_TOKENS, max(self.cache_length // 8, 1))
            if not 0 <= self.init_grace_tokens < self.cache_length:
                raise ValueError(
                    f'kv_init_grace_tokens must be in [0, {self.cache_length}), got {self.init_grace_tokens}')
            self.grace_period = 0
            self.max_chunk_size = None
        else:
            if self.max_chunk_size is not None:
                if not 0 < self.max_chunk_size <= self.cache_length:
                    raise ValueError(
                        f'kv_max_chunk_size must be in (0, {self.cache_length}], got {self.max_chunk_size}')
                if self.max_chunk_size > self.cache_length // 2:
                    # keys_values: "too large to provide savings. Switching it off."
                    self.max_chunk_size = None
            if not 0 <= self.grace_period < self.cache_length:
                raise ValueError(f'kv_grace_period must be in [0, {self.cache_length}), got {self.grace_period}')
            if not 0 <= self.keep_initial_fraction < 1:
                raise ValueError(f'kv_keep_initial_fraction must be in [0, 1), got {self.keep_initial_fraction}')
        if self.prefill_chunk_size <= 0:
            raise ValueError(f'kv_prefill_chunk_size must be positive, got {self.prefill_chunk_size}')
        if self.evict_every < 1:
            raise ValueError(f'kv_evict_every must be >= 1, got {self.evict_every}')
        if self.evict_every > self.max_forward_length:
            raise ValueError(f'kv_evict_every ({self.evict_every}) cannot exceed the longest chunk the cache accepts '
                             f'({self.max_forward_length})')

    @property
    def is_score_policy(self) -> bool:
        return self.policy in SCORE_POLICIES

    @property
    def max_forward_length(self) -> int:
        """Longest chunk a full cache accepts (keys_values ``max_forward_length``)."""
        if self.policy == 'lastrec':
            return self.cache_length - self.init_grace_tokens
        length = self.cache_length - self.grace_period
        return length if self.max_chunk_size is None else min(length, self.max_chunk_size)

    def chunk_sizes(self, num_tokens: int, done: int = 0, fill: int = 0) -> list:
        """Chunk lengths for reading ``num_tokens`` tokens into a cache that has already processed ``done``.

        Follows keys_values ``create_chunk_sizes``: the first chunk of a fresh cache takes up to K tokens, later
        chunks have ``prefill_chunk_size`` tokens, and a chunk never straddles the point where the cache becomes
        full (a score policy has no victims to choose from before that).

        Args:
            num_tokens: Number of new tokens to read.
            done: Tokens the cache has processed before.
            fill: Occupied slots before.
        """
        chunk = min(self.prefill_chunk_size, self.max_forward_length)
        sizes = []
        remaining = num_tokens
        if done == 0 and remaining > 0:
            first = min(self.cache_length, remaining)
            sizes.append(first)
            remaining -= first
            fill = first
        while remaining > 0:
            size = min(chunk, remaining)
            free = self.cache_length - fill
            if 0 < free < size:
                size = free
            sizes.append(size)
            remaining -= size
            fill = min(fill + size, self.cache_length)
        return sizes
