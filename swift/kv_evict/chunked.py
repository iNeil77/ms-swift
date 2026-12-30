# Copyright (c) ModelScope Contributors. All rights reserved.
"""Eviction decided inside the training forward, for supervised fine-tuning through the cache.

keys_values trains through a forward that reads the sequence in chunks: before a chunk is read, the policy
overwrites as many slots as the chunk has tokens, and the chunk then attends over what the cache holds. The
decisions are discrete and are held fixed for the gradient, which flows through the whole sequence, cached
keys and values included.

Here the same function is computed inside the ordinary full-sequence forward. Eviction is local to an
attention layer and a KV head: which tokens a layer evicts depends only on the attention weights of that
layer. So each attention layer, given its queries, keys and values for the whole sequence,

1. works out its eviction times without gradient, reading the sequence chunk by chunk through the same
   :class:`~swift.kv_evict.cache.EvictingLayer` the rollout engine uses, and
2. computes its output with :func:`~swift.kv_evict.attention.replay_attention` under those times.

No separate pass over the model is needed, and under Ulysses sequence parallelism each rank does this for the
heads it holds. The times are kept on the per-batch :class:`ChunkedEviction`, so a layer that gradient
checkpointing recomputes in the backward pass uses the decisions of its forward pass.
"""
import torch
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .cache import EvictingLayer
from .config import NEVER, EvictionConfig


def _identity(tensor):
    return tensor


def slot_weights_sdpa(query: torch.Tensor, key: torch.Tensor, allowed: Optional[torch.Tensor],
                      scaling: float) -> torch.Tensor:
    """Attention each key receives, summed over the queries and averaged over the query heads of its KV head.

    The output of attention is linear in the values: ``out[i] = sum_m A[i, m] v[m]``. With a zero probe in
    place of the values, the gradient of ``sum_i out[i]`` with respect to the probe is the column sum of the
    attention matrix, which is what the score policies accumulate. This gets it from the fast masked kernel
    without writing the attention matrix out.

    The kernel works in the model's dtype. In float32 the result equals :func:`~swift.kv_evict.attention.slot_weights`
    to rounding. In half precision it has about 3 significant digits, which is enough to reorder nearly tied
    slots: a few percent of the eviction decisions then differ from those taken with float32 weights.

    Args:
        query: ``(B, Hq, n, D)``; key: ``(B, Hkv, M, D)``; allowed: ``(B, Hkv, n, M)`` bool or ``None``.

    Returns:
        ``(B, Hkv, M)`` float32.
    """
    batch, q_heads, num, head_dim = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    groups = q_heads // kv_heads
    # This small graph lives and dies here. Non-reentrant gradient checkpointing (the default of `transformers`)
    # intercepts what graphs inside a checkpointed layer save for their backward, and would recompute the whole
    # layer every time the gradient below is taken. Identity hooks on top of its hooks keep this graph's saved
    # tensors out of that bookkeeping.
    with torch.autograd.graph.saved_tensors_hooks(_identity, _identity), torch.enable_grad():
        probe = torch.zeros((batch * kv_heads, 1, keys, head_dim),
                            dtype=key.dtype,
                            device=key.device,
                            requires_grad=True)
        out = torch.nn.functional.scaled_dot_product_attention(
            query.detach().reshape(batch * kv_heads, groups, num, head_dim),
            key.detach().reshape(batch * kv_heads, 1, keys, head_dim).expand(-1, groups, -1, -1),
            probe.expand(-1, groups, -1, -1),
            attn_mask=None if allowed is None else allowed.reshape(batch * kv_heads, 1, num, keys),
            scale=scaling)
        (grad, ) = torch.autograd.grad(out[..., 0].sum(), probe)
    return (grad[:, 0, :, 0].float() / groups).reshape(batch, kv_heads, keys)


def _read_span(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, cfg: EvictionConfig, scaling: float,
               score_kernel: str) -> torch.Tensor:
    """Eviction times of sequences that start at position 0 and have the same length: ``(B, Hkv, T)`` int32,
    :data:`~swift.kv_evict.config.NEVER` for tokens still cached at the end."""
    from .attention import chunk_slot_weights, slot_weights
    batch, length = query.shape[0], query.shape[2]
    layer = EvictingLayer(cfg, 0, length)
    pos = 0
    for size in cfg.chunk_sizes(length):
        position_ids = (pos + torch.arange(size, device=query.device)).unsqueeze(0).expand(batch, -1)
        keys, values = layer.update(
            key[:, :, pos:pos + size], value[:, :, pos:pos + size], kwargs={'position_ids': position_ids})
        # The last chunk's scores decide nothing, and neither do positional policies' or the first chunk's.
        if cfg.is_score_policy and pos > 0 and pos + size < length:
            chunk_query = query[:, :, pos:pos + size]
            slots = layer.max_fill
            slot_pos = layer.slot_pos[:, :, :slots]
            if score_kernel == 'eager' and slots == cfg.cache_length and layer._all_full:
                weights = chunk_slot_weights(chunk_query, keys[:, :, :slots], slot_pos, pos, scaling,
                                             cfg.attn_block_bytes, cfg.tf32_scores)
            else:
                allowed = (slot_pos.unsqueeze(2) >= 0) & (
                    slot_pos.unsqueeze(2) <= layer.last_query_pos[:, None, :, None])
                if score_kernel == 'eager':
                    weights = slot_weights(chunk_query, keys[:, :, :slots], allowed, scaling, cfg.attn_block_bytes,
                                           cfg.tf32_scores)
                else:
                    weights = slot_weights_sdpa(chunk_query, keys[:, :, :slots], allowed, scaling)
            layer.post_attention(weights)
        pos += size
    return layer.evict_at[:, :, :length]


@torch.no_grad()
def chunked_record(query: torch.Tensor,
                   key: torch.Tensor,
                   value: torch.Tensor,
                   cfg: EvictionConfig,
                   scaling: float,
                   spans: Sequence[Tuple[int, int, int]],
                   score_kernel: str = 'eager',
                   skip_last_token: bool = True) -> torch.Tensor:
    """Eviction times of one attention layer when each sequence of the batch is read in chunks.

    Every sequence is read with its own chunk schedule, so its decisions do not depend on what else is in the
    batch; sequences with the same extent are read together.

    Args:
        query: ``(B, Hq, T, D)``; key, value: ``(B, Hkv, T, D)`` of the full batch.
        spans: ``(row, start, end)`` of each sequence, as :func:`~swift.kv_evict.record.sequence_spans` gives.
        score_kernel: ``eager`` or ``sdpa``, how attention weights are obtained for the scores.
        skip_last_token: Read each sequence without its final token, as keys_values does: the final token is
            a target only, and the logits at its position enter no loss. The chunk schedule is then that of
            ``T - 1`` tokens, which decides how many tokens are evicted before the last chunk. The final token
            itself attends to what the cache holds at the end.

    Returns:
        ``(B, Hkv, T)`` int32 in batch coordinates: the index of the first query that must not attend to each
        key. Positions outside every span (padding) are visible to themselves only.
    """
    batch, kv_heads, length = key.shape[0], key.shape[1], key.shape[2]
    device = key.device
    evict_at = (torch.arange(length, device=device) + 1).expand(batch, kv_heads, length).clone()
    groups: Dict[Tuple[int, int], List[int]] = {}
    for row, start, end in spans:
        groups.setdefault((start, end), []).append(row)
    for (start, end), rows in groups.items():
        stop = read_end(start, end, skip_last_token)
        if stop - start <= cfg.cache_length:
            # The sequence fits the cache: it is read as one chunk and nothing is evicted.
            evict_at[rows, :, start:end] = end
            continue
        if len(rows) == batch and rows == list(range(batch)):
            q, k, v = query[:, :, start:stop], key[:, :, start:stop], value[:, :, start:stop]
        else:
            index = torch.tensor(rows, device=device)
            q, k, v = (t.index_select(0, index)[:, :, start:stop] for t in (query, key, value))
        times = _read_span(q.detach(), k.detach(), v.detach(), cfg, scaling, score_kernel).to(torch.int64)
        times = torch.where(times == NEVER, torch.full_like(times, end), times + start).clamp(max=end)
        for i, row in enumerate(rows):
            evict_at[row, :, start:stop] = times[i]
    return evict_at.to(torch.int32)


def read_end(start: int, end: int, skip_last_token: bool) -> int:
    """End of the part of the sequence ``start:end`` that is read into the cache."""
    return end - 1 if skip_last_token and end - start > 1 else end


class ChunkedEviction:
    """Per-batch state of a training forward that takes its own eviction decisions (SFT).

    It is passed to the model as the keyword :data:`~swift.kv_evict.config.KV_EVICT_KEY`, like the
    :class:`~swift.kv_evict.record.ReplayBatch` of a rollout. Each attention layer stores its eviction times
    here the first time it runs in a forward and reads them back if it is recomputed for the backward pass.

    Args:
        cfg: Cache and policy parameters; ``cfg.prefill_chunk_size`` is the chunk the sequences are read in.
        spans: ``(row, start, end)`` of every sequence of the batch.
        impl, chunk, kernel, checkpoint_chunks, block_bytes: As for :class:`~swift.kv_evict.record.ReplayBatch`.
        score_kernel: ``eager`` or ``sdpa``, see ``kv_score_kernel``.
        skip_last_token: See :func:`chunked_record`.
    """

    def __init__(self,
                 cfg: EvictionConfig,
                 spans: Sequence[Tuple[int, int, int]],
                 impl: str = 'gather',
                 chunk: int = 1024,
                 kernel: str = 'sdpa',
                 score_kernel: str = 'eager',
                 checkpoint_chunks: Optional[bool] = None,
                 block_bytes: int = 2 * 2**30,
                 skip_last_token: bool = True):
        if impl not in ('dense', 'chunked', 'gather'):
            raise ValueError(f"replay_attn_impl must be 'dense', 'chunked' or 'gather', got {impl!r}")
        if kernel not in ('sdpa', 'eager'):
            raise ValueError(f"replay_attn_kernel must be 'sdpa' or 'eager', got {kernel!r}")
        if score_kernel not in ('eager', 'sdpa'):
            raise ValueError(f"kv_score_kernel must be 'eager' or 'sdpa', got {score_kernel!r}")
        self.cfg = cfg
        self.spans = list(spans)
        self.impl = impl
        self.chunk = chunk
        self.kernel = kernel
        self.score_kernel = score_kernel
        self.checkpoint_chunks = checkpoint_chunks
        self.block_bytes = block_bytes
        self.skip_last_token = skip_last_token
        self.records: Dict[int, torch.Tensor] = {}
        self.consumed: Set[int] = set()

    def begin_forward(self) -> None:
        """Forget the decisions of an earlier forward. Call once before each forward of the batch, not
        before its backward pass."""
        self.records = {}
        self.consumed = set()

    def check_consumed(self, num_layers: int) -> None:
        """Raise unless every attention layer took part in the forward that just ran."""
        if len(self.consumed) != num_layers:
            missing = sorted(set(range(num_layers)) - self.consumed)
            raise RuntimeError(
                f'Training through the evicting cache is on, but {len(missing)} of {num_layers} attention layers '
                f'ran dense (first: {missing[:4]}). The model must run with `attn_impl` sdpa or flash_attention_2 '
                'and must pass its keyword arguments down to the attention function.')

    def boundaries(self, length: int) -> Optional[List[int]]:
        """Chunk starts for the attention under the recorded decisions. If the batch is one sequence, they
        follow the chunks it was read in, so that no eviction falls inside a chunk."""
        if len(self.spans) != 1:
            return None
        _, start, end = self.spans[0]
        edges, pos = {0, start, end, length}, start
        # A final token that is not read attends with the last chunk: nothing is evicted in between.
        for size in self.cfg.chunk_sizes(read_end(start, end, self.skip_last_token) - start):
            # The first chunk can be as long as the cache; cut it to the attention chunk.
            edges.update(range(pos, pos + size, self.chunk))
            pos += size
        edges.update(range(end, length, self.chunk))
        return sorted(e for e in edges if e < length)

    def fits_cache(self, start: int, end: int) -> bool:
        """Whether the sequence ``start:end`` is read as one chunk, without eviction."""
        return read_end(start, end, self.skip_last_token) - start <= self.cfg.cache_length

    def span_boundaries(self, length: int) -> List[int]:
        """Chunk starts for the attention of one sequence of ``length`` tokens, relative to its first token."""
        edges, pos = {0}, 0
        for size in self.cfg.chunk_sizes(read_end(0, length, self.skip_last_token)):
            edges.update(range(pos, pos + size, self.chunk))
            pos += size
        return sorted(e for e in edges if e < length)

    def eviction_stats(self) -> Dict[str, float]:
        """Share of (layer, head, token) entries evicted before the end of their sequence, for logging."""
        if not self.records:
            return {}
        total = evicted = 0
        for record in self.records.values():
            for row, start, end in self.spans:
                times = record[row, :, start:end]
                total += times.numel()
                evicted += int((times < end).sum())
        return {'evicted_fraction': evicted / max(total, 1)}
