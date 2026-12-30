# Copyright (c) ModelScope Contributors. All rights reserved.
"""Attention for the evicting cache: over the slot buffer in rollouts, and replayed in the training forward.

Two kernels compute the same masked attention. :func:`attend` is written out (softmax in at least float32,
weighted values in the model's dtype) and also returns the attention each key received, which the score
policies need; when it does, the logits are computed in float32 as well, as keys_values does.
:func:`attend_sdpa` calls ``scaled_dot_product_attention`` with a boolean mask; it is several times faster and
needs little memory, and is used wherever no weights are needed: the training forward, the first prompt chunk
and ``lastrec`` rollouts. The two agree to rounding (4e-7 in float32), so the trainer's log-probs at the rollout
weights equal the sampling log-probs up to the numerical noise that any two evaluation orders of a
half-precision model have.

The functions are reached through the ``transformers`` attention registry. :func:`install` wraps the registered
``sdpa`` and flash functions; the wrapper acts only when the model call carries the keyword
:data:`~swift.kv_evict.config.KV_EVICT_KEY` and is the stock function otherwise. Under Ulysses sequence
parallelism ms-swift keeps the stock functions as ``*_origin`` and calls them after the all-to-all, so the
wrapper sits there and sees the whole sequence for the heads of its rank.
"""
import contextlib
import torch
import torch.utils.checkpoint
from torch.nn.attention import SDPBackend, sdpa_kernel
from typing import Callable, Optional, Sequence, Tuple

from .cache import EvictingCache, EvictingLayer
from .chunked import ChunkedEviction, chunked_record
from .config import KV_EVICT_KEY
from .record import ReplayBatch

_WRAPPED = '_kv_evict_wrapped'
#: Above this length the query chunks of the written-out kernel are recomputed in the backward pass by default.
CHECKPOINT_CHUNKS_ABOVE = 8192
#: The fast kernel recomputes its query chunks in the backward pass by default if one layer would otherwise
#: keep more than this many bytes of gathered keys and values.
CHECKPOINT_CHUNKS_BYTES = 16 * 2**30


@contextlib.contextmanager
def _tensor_cores(enabled: bool):
    """Let a float32 matmul run on tensor cores (TF32) for the duration of the block.

    TF32 rounds the *inputs* of a product to 11 significant bits and accumulates in float32. Values that come
    from a half-precision tensor have at most 11 (float16) or 8 (bfloat16) significant bits, so the inputs lose
    nothing, and the largest error of a logit is that of the plain float32 matmul. The accumulation is less
    careful, though: on the queries and keys of Qwen3-4B the typical error of an attention weight is about 10
    times that of the plain matmul (5e-7 against 3e-8 relative). That is still far below half precision, but
    enough to rank nearly tied slots differently, so it is an option (``kv_score_kernel=tf32``), not the default.
    keys_values' command line turns TF32 on for all float32 matmuls (``set_float32_matmul_precision('high')``).
    It must not be used on float32 data, where the inputs would lose precision.
    """
    if not enabled or torch.backends.cuda.matmul.allow_tf32:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False


def _logits(query: torch.Tensor,
            key: torch.Tensor,
            allowed: Optional[torch.Tensor],
            scaling: float,
            widen: bool,
            tf32: bool = False) -> torch.Tensor:
    """Scaled and masked attention logits, ``(B, Hkv, G, n, M)`` for ``G`` query heads per KV head.

    The query heads of one KV head are laid side by side in one matrix product, so the keys are not copied per
    query head (a broadcast ``matmul`` would do that, which is most of the cost of a decode step).

    Args:
        widen: Compute the logits in float32 from half-precision queries and keys.
        tf32: With ``widen`` on a GPU, do that on tensor cores (see :func:`_tensor_cores`).
    """
    batch, q_heads, num, head_dim = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    groups = q_heads // kv_heads
    half = widen and query.dtype.itemsize < 4
    if half:
        query, key = query.float(), key.float()
    query = query.reshape(batch, kv_heads, groups * num, head_dim)
    with _tensor_cores(half and tf32 and query.is_cuda):
        if num == 1:
            # A decode step: keys times the few queries, with the keys as stored.
            logits = torch.matmul(key, query.transpose(-1, -2)).transpose(-1, -2)
        else:
            logits = torch.matmul(query, key.transpose(-1, -2))
    logits = logits.reshape(batch, kv_heads, groups, num, keys)
    if allowed is None:
        return logits.mul_(scaling)
    # Scale and mask in one pass over the logits. Adding 0 leaves the scaled logit as it is.
    zero = torch.zeros((), dtype=logits.dtype, device=logits.device)
    mask = torch.where(allowed, zero, torch.finfo(logits.dtype).min).unsqueeze(2)
    return torch.addcmul(mask, logits, torch.full_like(zero, scaling))


def attend(query: torch.Tensor,
           key: torch.Tensor,
           value: torch.Tensor,
           allowed: Optional[torch.Tensor],
           scaling: float,
           need_weights: bool = False,
           dropout: float = 0.0,
           tf32: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Masked attention with grouped queries.

    Args:
        query: ``(B, Hq, n, D)``.
        key, value: ``(B, Hkv, M, D)``; query head ``j`` reads KV head ``j // (Hq // Hkv)``.
        allowed: ``(B, Hkv, n, M)`` bool (or broadcastable to it), True where the query may attend; ``None``
            allows everything.
        scaling: Factor on the logits, as the model's attention module passes it.
        need_weights: Also return the attention weights summed over the queries and averaged over the query
            heads of each KV head, ``(B, Hkv, M)`` float32 (what keys_values feeds its scores).
        tf32: Compute the float32 logits of a half-precision model on tensor cores (``need_weights`` only).

    Returns:
        ``(B, Hq, n, D)`` attention output and the weights or ``None``.
    """
    batch, q_heads, num, head_dim = query.shape
    kv_heads = key.shape[1]
    groups = q_heads // kv_heads
    # Scores rank thousands of slots, many of them nearly tied, and logits rounded to half precision (3
    # significant digits) reorder them. keys_values computes its weights from float32 queries and keys.
    logits = _logits(query, key, allowed, scaling, widen=need_weights, tf32=tf32)
    # Half precision takes the softmax in float32 (as the eager attention of `transformers` does); float32
    # and float64 models keep their own precision.
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32 if logits.dtype.itemsize < 4 else None)
    weights = probs.sum(dim=3).mean(dim=2).float() if need_weights else None
    probs = probs.to(value.dtype)
    if dropout > 0.0:
        probs = torch.nn.functional.dropout(probs, p=dropout, training=True)
    out = torch.matmul(probs.reshape(batch, kv_heads, groups * num, -1), value)
    return out.reshape(batch, q_heads, num, head_dim), weights


def slot_weights(query: torch.Tensor,
                 key: torch.Tensor,
                 allowed: Optional[torch.Tensor],
                 scaling: float,
                 block_bytes: int = 2 * 2**30,
                 tf32: bool = False) -> torch.Tensor:
    """The weights :func:`attend` returns, without computing the attention output: ``(B, Hkv, M)`` float32."""
    batch, q_heads, num = query.shape[:3]
    block = _block_size(batch, q_heads, key.shape[2], block_bytes)
    weights = None
    for start in range(0, num, block):
        logits = _logits(
            query[:, :, start:start + block],
            key,
            None if allowed is None else allowed[:, :, start:start + block],
            scaling,
            widen=True,
            tf32=tf32)
        part = torch.softmax(logits, dim=-1).sum(dim=3).mean(dim=2).float()
        weights = part if weights is None else weights + part
    return weights


def chunk_slot_weights(query: torch.Tensor,
                       key: torch.Tensor,
                       slot_pos: torch.Tensor,
                       first: int,
                       scaling: float,
                       block_bytes: int = 2 * 2**30,
                       tf32: bool = False) -> torch.Tensor:
    """The result of :func:`slot_weights` for a chunk of queries that has just been written into a full cache.

    Query ``i`` of the chunk is at position ``first + i``. Every slot holds a token; a query sees the tokens from
    before the chunk and the chunk's tokens up to itself. Only the chunk's own columns need a mask, so the
    slots are reordered to put them last, in token order, and the mask is a small triangle instead of a pass
    over all logits.

    Args:
        query: ``(B, Hq, n, D)``; key: ``(B, Hkv, M, D)``.
        slot_pos: ``(B, Hkv, M)`` position of the token in each slot, all ``>= 0``; exactly ``n`` slots per row
            and head hold the positions ``first .. first + n - 1``.

    Returns:
        ``(B, Hkv, M)`` float32, by slot.
    """
    batch, q_heads, num, head_dim = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    own = slot_pos >= first
    b_idx, h_idx, m_idx = own.nonzero(as_tuple=True)
    new_slots = torch.empty((batch, kv_heads, num), dtype=torch.long, device=key.device)
    new_slots[b_idx, h_idx, slot_pos[b_idx, h_idx, m_idx] - first] = m_idx
    order = torch.cat([(~own).nonzero()[:, 2].view(batch, kv_heads, keys - num), new_slots], dim=-1)
    key = key.gather(2, order.unsqueeze(-1).expand(-1, -1, -1, head_dim))
    steps = torch.arange(num, device=key.device)
    later = steps.view(1, -1) > steps.view(-1, 1)  # (query, own token): the token comes after the query
    block = _block_size(batch, q_heads, keys, block_bytes)
    weights = None
    for start in range(0, num, block):
        logits = _logits(query[:, :, start:start + block], key, None, scaling, widen=True, tf32=tf32)
        logits[..., keys - num:].masked_fill_(later[start:start + block], torch.finfo(logits.dtype).min)
        part = torch.softmax(logits, dim=-1).sum(dim=3).mean(dim=2).float()
        weights = part if weights is None else weights + part
    return torch.empty_like(weights).scatter_(-1, order, weights)


#: Use the cuDNN backend of ``scaled_dot_product_attention`` for the chunks whose shape repeats, whatever the
#: process setting. Importing vLLM switches the backend off (``vllm/platforms/cuda.py``), which every GRPO process
#: does; the kernel that then runs is 2.6 times slower in the forward pass and 4.6 times slower with its backward
#: pass for a chunk of 1024 queries over 17k keys. Set to False if cuDNN fails on some configuration.
USE_CUDNN_SDPA = True
#: cuDNN builds a plan for every new shape (about 60 ms, 140 ms with the backward pass) and keeps it, with about
#: 3.5 MB of host memory, for the life of the process. Shapes that occur once per sequence (its last, shorter
#: chunk; a short sequence as a whole) would cost more than they save and grow the process without bound, so
#: they go to the other backends, and no more than this many distinct shapes are given to cuDNN.
CUDNN_SHAPE_LIMIT = 128
_CUDNN_SHAPES: set = set()
_WITH_CUDNN = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
_WITHOUT_CUDNN = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, repeats: bool = False, **kwargs) -> torch.Tensor:
    """``scaled_dot_product_attention`` on the backend that suits the shape of the call.

    Args:
        repeats: The shape of this call recurs (a full query chunk over a full cache, a decode step), so a
            cuDNN plan for it pays off.

    The backend is chosen when the call runs, so the choice has to be made here: a layer that gradient
    checkpointing recomputes in the backward pass comes through this function again. Heads of 256 dimensions
    never use cuDNN, whose backward pass returns NaN query gradients for them with an explicit mask
    (https://github.com/pytorch/pytorch/issues/206817).
    """
    if not query.is_cuda:
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)
    use = False
    if repeats and USE_CUDNN_SDPA and query.shape[-1] != 256:
        mask = kwargs.get('attn_mask')
        shape = (query.shape[0], query.shape[1], query.shape[2], key.shape[2], query.dtype,
                 None if mask is None else mask.shape[0], torch.is_grad_enabled())
        if shape in _CUDNN_SHAPES or len(_CUDNN_SHAPES) < CUDNN_SHAPE_LIMIT:
            _CUDNN_SHAPES.add(shape)
            use = True
    if use == torch.backends.cuda.cudnn_sdp_enabled():
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)
    with sdpa_kernel(_WITH_CUDNN if use else _WITHOUT_CUDNN):
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)


def attend_sdpa(query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                allowed: Optional[torch.Tensor],
                scaling: float,
                dropout: float = 0.0,
                causal: bool = False,
                repeats: bool = False) -> torch.Tensor:
    """The attention output of :func:`attend`, computed by ``torch`` scaled dot product attention.

    Visibility differs between KV heads but is shared by the query heads of one KV head. Folding the KV heads
    into the batch dimension lets the mask broadcast over the query heads, which is what the fast masked
    kernel needs.

    Args:
        allowed: ``(B, Hkv, n, M)`` bool, or ``(1, 1, n, M)`` for a mask shared by all rows and heads, or
            ``None``. With ``None``, ``causal`` selects plain causal attention (query ``i`` sees keys
            ``0..i``; needs ``n == M``).
        repeats: The shape of the call recurs (see :func:`_sdpa`).
    """
    batch, q_heads, num, head_dim = query.shape
    kv_heads, keys = key.shape[1], key.shape[2]
    groups = q_heads // kv_heads
    if allowed is None:
        if groups > 1:
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
        return _sdpa(query, key, value, repeats=repeats, dropout_p=dropout, is_causal=causal, scale=scaling)
    query = query.reshape(batch * kv_heads, groups, num, head_dim)
    key = key.reshape(batch * kv_heads, 1, keys, head_dim).expand(-1, groups, -1, -1)
    value = value.reshape(batch * kv_heads, 1, keys, head_dim).expand(-1, groups, -1, -1)
    if allowed.shape[0] * allowed.shape[1] != 1:  # otherwise one mask for all rows and heads
        allowed = allowed.expand(batch, kv_heads, -1, -1).reshape(batch * kv_heads, 1, num, keys)
    out = _sdpa(query, key, value, repeats=repeats, attn_mask=allowed, dropout_p=dropout, scale=scaling)
    return out.reshape(batch, q_heads, num, head_dim)


def _block_size(batch: int, q_heads: int, keys: int, block_bytes: int) -> int:
    return max(1, block_bytes // max(batch * q_heads * keys * 4, 1))


# --------------------------------------------------------------------------------------------- rollout
def rollout_attention(layer: EvictingLayer, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                      scaling: float) -> torch.Tensor:
    """Attention of one model call over the slot buffer, followed by the score update.

    A query at position ``p`` sees a slot if it is occupied by a token at a position ``<= p``. The first call
    of a sequence is plain causal attention over its own tokens and feeds no scores.
    """
    batch, q_heads, num, _ = query.shape
    if layer.last_num != num:
        raise RuntimeError('The cache layer was not updated for this attention call')
    slots = layer.max_fill
    key, value = key[:, :, :slots], value[:, :, :slots]
    slot_pos = layer.slot_pos[:, :, :slots]
    query_pos = layer.last_query_pos
    need_weights = layer.cfg.is_score_policy and not layer.last_was_prefill
    if not need_weights:
        if layer.last_was_prefill:
            # Slots hold positions 0..num-1 in order: plain causal attention.
            out = attend_sdpa(query, key, value, None, scaling, causal=True)
        else:
            allowed = (slot_pos.unsqueeze(2) >= 0) & (slot_pos.unsqueeze(2) <= query_pos[:, None, :, None])
            # A decode step and a full prompt chunk over a full cache have shapes that come again.
            repeats = slots == layer.cfg.cache_length and num in (1, layer.cfg.prefill_chunk_size)
            out = attend_sdpa(query, key, value, allowed, scaling, repeats=repeats)
        return out.transpose(1, 2).contiguous()
    block = _block_size(batch, q_heads, slots, layer.cfg.attn_block_bytes)
    outputs, weights = [], None
    for start in range(0, num, block):
        end = min(start + block, num)
        allowed = (slot_pos.unsqueeze(2) >= 0) & (slot_pos.unsqueeze(2) <= query_pos[:, None, start:end, None])
        out, w = attend(
            query[:, :, start:end], key, value, allowed, scaling, need_weights=True, tf32=layer.cfg.tf32_scores)
        outputs.append(out)
        weights = w if weights is None else weights + w
    layer.post_attention(weights)
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
    return out.transpose(1, 2).contiguous()


# --------------------------------------------------------------------------------------------- replay
def _visible_keys(alive: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Indices of the True entries of each row of ``alive`` (``(B, H, N)``), padded to the longest row.

    Returns ``(index, valid)`` of shape ``(B, H, M)``; padding entries have index 0 and ``valid`` False.
    """
    counts = alive.sum(dim=-1)
    width = max(int(counts.max()), 1)
    rank = alive.cumsum(dim=-1) - 1
    b_idx, h_idx, k_idx = alive.nonzero(as_tuple=True)
    index = torch.zeros((*alive.shape[:2], width), dtype=torch.long, device=alive.device)
    index[b_idx, h_idx, rank[b_idx, h_idx, k_idx]] = k_idx
    valid = torch.arange(width, device=alive.device).view(1, 1, -1) < counts.unsqueeze(-1)
    return index, valid


def _replay_chunk(query: torch.Tensor,
                  key: torch.Tensor,
                  value: torch.Tensor,
                  evict_at: torch.Tensor,
                  start: int,
                  end: int,
                  scaling: float,
                  gather: bool,
                  dropout: float,
                  block_bytes: int,
                  kernel: str = 'sdpa',
                  repeats: bool = False) -> torch.Tensor:
    """Attention output for the queries ``start:end`` under the rule ``k <= q < evict_at[k]``.

    The keys are laid out as the earlier keys followed by the chunk's own keys. With ``gather`` the earlier
    keys are only those still visible to the first query of the chunk. In positions relative to the chunk, key
    ``m`` is visible to query ``i`` iff ``i < hi[m]``, and a key of the chunk additionally needs ``m <= i``.
    """
    device = query.device
    num = end - start
    idx_dtype = torch.int16 if num < 2**15 else torch.int32
    rel = torch.arange(num, device=device, dtype=idx_dtype)
    hi_chunk = (evict_at[:, :, start:end] - start).clamp(max=num).to(idx_dtype)
    if start == 0:
        hi_old = None
        keys, values = key[:, :, :end], value[:, :, :end]
    else:
        earlier = evict_at[:, :, :start]
        alive = earlier > start if gather else None
        if gather and bool(alive.all()):
            # Nothing was evicted before this chunk (the first K tokens of a sequence, or a sequence that fits
            # the cache): all earlier keys are visible and no copy is needed.
            gather = False
        if gather:
            # Keys visible to at least one query of the chunk: those alive at its first query.
            index, valid = _visible_keys(alive)
            hi_old = (earlier.gather(-1, index) - start).clamp(max=num).to(idx_dtype)
            hi_old = hi_old.masked_fill(~valid, 0)
            # One gather for the earlier keys and the chunk's own, so the large tensors are copied once.
            own = torch.arange(start, end, device=device).expand(*index.shape[:2], -1)
            expanded = torch.cat([index, own], dim=-1).unsqueeze(-1).expand(-1, -1, -1, key.shape[-1])
            keys, values = key.gather(2, expanded), value.gather(2, expanded)
        else:
            keys, values = key[:, :, :end], value[:, :, :end]
            hi_old = (earlier - start).clamp(min=0, max=num).to(idx_dtype)

    causal = rel.view(-1, 1) >= rel.view(1, -1)  # (num, num): key m of the chunk is not after query i
    # In the prompt, the rollout evicts at chunk boundaries. A chunk that lines up with them sees all of its
    # earlier keys throughout, so one small mask serves every row and head.
    uniform = bool((hi_chunk == num).all()) and (hi_old is None or bool((hi_old == num).all()))
    if uniform and start == 0 and kernel == 'sdpa':
        # The first chunk of a sequence that keeps all its own tokens: plain causal attention, no mask to build.
        return attend_sdpa(query, keys, values, None, scaling, dropout=dropout, causal=True)
    if uniform:
        old = keys.shape[2] - num
        allowed = torch.cat([torch.ones((num, old), dtype=torch.bool, device=device), causal], dim=1)[None, None]
    else:
        allowed = causal[None, None] & (rel.view(1, 1, -1, 1) < hi_chunk.unsqueeze(2))
        if hi_old is not None:
            allowed = torch.cat([rel.view(1, 1, -1, 1) < hi_old.unsqueeze(2), allowed], dim=-1)

    if kernel == 'sdpa':
        return attend_sdpa(query, keys, values, allowed, scaling, dropout=dropout, repeats=repeats)
    batch, q_heads = query.shape[:2]
    block = _block_size(batch, q_heads, keys.shape[2], block_bytes)
    outputs = []
    for blk in range(0, num, block):
        out, _ = attend(
            query[:, :, blk:blk + block], keys, values, allowed[:, :, blk:blk + block], scaling, dropout=dropout)
        outputs.append(out)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


def replay_attention(query: torch.Tensor,
                     key: torch.Tensor,
                     value: torch.Tensor,
                     evict_at: torch.Tensor,
                     scaling: float,
                     impl: str = 'chunked',
                     chunk: int = 1024,
                     dropout: float = 0.0,
                     checkpoint_chunks: Optional[bool] = None,
                     block_bytes: int = 2 * 2**30,
                     kernel: str = 'sdpa',
                     boundaries: Optional[Sequence[int]] = None) -> torch.Tensor:
    """Full-sequence attention that reproduces what an evicting rollout saw.

    Query ``q`` attends to key ``k`` iff ``k <= q < evict_at[..., k]``. Three implementations of this rule:

    - ``dense``: one mask over the whole sequence; the reference, for short sequences.
    - ``chunked``: the same computation one query chunk at a time, over all earlier keys.
    - ``gather``: for each query chunk, attend only over the keys visible to it (at most ``K + chunk``).

    Args:
        query: ``(B, Hq, T, D)``; key, value: ``(B, Hkv, T, D)``.
        evict_at: ``(B, Hkv, T')`` int32 with ``T' <= T``; positions past ``T'`` (padding added by sequence
            parallelism) are treated as visible to themselves only.
        checkpoint_chunks: Recompute each chunk in the backward pass instead of keeping what it saved for
            autograd (its gathered keys and values; with the ``eager`` kernel also its probabilities).
            ``None`` decides by size: for the ``eager`` kernel, on for ``T`` above
            :data:`CHECKPOINT_CHUNKS_ABOVE`; for ``sdpa``, on if a layer would keep more than
            :data:`CHECKPOINT_CHUNKS_BYTES`.
        kernel: ``sdpa`` (:func:`attend_sdpa`) or ``eager`` (:func:`attend`, the reference).
        boundaries: Sorted starts of the query chunks (the first must be 0), instead of a uniform ``chunk``.
            Chunks that begin where the cache was evicted from need only one small mask for all rows and heads.

    Returns:
        ``(B, T, Hq, D)``, the layout the ``transformers`` attention functions return.
    """
    length = query.shape[2]
    if evict_at.shape[-1] < length:
        extra = torch.arange(evict_at.shape[-1], length, device=evict_at.device, dtype=evict_at.dtype) + 1
        evict_at = torch.cat([evict_at, extra.expand(*evict_at.shape[:2], -1)], dim=-1)
    elif evict_at.shape[-1] > length:
        raise ValueError(f'The eviction record covers {evict_at.shape[-1]} positions, the forward only {length}')
    if kernel == 'sdpa' and bool((evict_at == length).all()):
        # Nothing is evicted (a sequence that fits the cache, and no padding): plain causal attention in one call.
        return attend_sdpa(query, key, value, None, scaling, dropout=dropout, causal=True).transpose(1, 2).contiguous()
    if impl == 'dense':
        chunk = length
    gather = impl == 'gather'
    if checkpoint_chunks is None:
        if kernel == 'eager':
            # The written-out kernel keeps the attention probabilities of every chunk for its backward.
            checkpoint_chunks = length > CHECKPOINT_CHUNKS_ABOVE
        else:
            # The fast kernel keeps each chunk's keys and values. Under layer-level gradient checkpointing only
            # one layer's worth is alive at a time, so recomputing chunks pays off only when that is large.
            last = max(length - chunk, 0)
            keys_per_chunk = int((evict_at[:, :, :last] > last).sum(-1).max()) + chunk if gather and last else length
            saved = (length // chunk
                     + 1) * 2 * key.shape[0] * key.shape[1] * keys_per_chunk * key.shape[-1] * key.element_size()
            checkpoint_chunks = saved > CHECKPOINT_CHUNKS_BYTES
    use_checkpoint = checkpoint_chunks and torch.is_grad_enabled() and (query.requires_grad or key.requires_grad
                                                                        or value.requires_grad)
    if boundaries is None or impl == 'dense':
        starts = list(range(0, length, chunk))
    else:
        starts = [int(b) for b in boundaries if b < length]
        if not starts or starts[0] != 0:
            raise ValueError('`boundaries` must start at 0')
    outputs = []
    ends = starts[1:] + [length]
    # Chunks of the usual length have shapes that come again in this and in other sequences.
    usual = max(set(e - s for s, e in zip(starts, ends)), key=[e - s for s, e in zip(starts, ends)].count)
    for start, end in zip(starts, ends):
        q_chunk = query[:, :, start:end]
        repeats = end - start == usual and len(starts) > 2
        if use_checkpoint:

            def run(q, k, v, start=start, end=end, repeats=repeats):
                return _replay_chunk(q, k, v, evict_at, start, end, scaling, gather, dropout, block_bytes, kernel,
                                     repeats)

            out = torch.utils.checkpoint.checkpoint(run, q_chunk, key, value, use_reentrant=False)
        else:
            out = _replay_chunk(q_chunk, key, value, evict_at, start, end, scaling, gather, dropout, block_bytes,
                                kernel, repeats)
        outputs.append(out)
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
    return out.transpose(1, 2).contiguous()


#: Sequences are attended to together if the longest is at most this many times the shortest (the shorter
#: ones are padded).
GROUP_LENGTH_RATIO = 1.5


def _length_groups(spans: Sequence[Tuple[int, int, int]]) -> list:
    """Split sequences into groups of similar length, shortest first."""
    groups, current = [], []
    for span in sorted(spans, key=lambda s: s[2] - s[1]):
        if current and span[2] - span[1] > GROUP_LENGTH_RATIO * (current[0][2] - current[0][1]):
            groups.append(current)
            current = []
        current.append(span)
    if current:
        groups.append(current)
    return groups


def _causal_group(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, out: torch.Tensor,
                  spans: Sequence[Tuple[int, int, int]], scaling: float, dropout: float) -> None:
    """Causal attention within each of ``spans`` (sequences that evict nothing), written into ``out``.

    The sequences are laid side by side, padded on the right to the longest. A padded position comes after
    every real position of its sequence, so no real query attends to it; what the padded queries produce is
    not copied back.
    """
    if len(spans) == 1:
        row, start, end = spans[0]
        part = attend_sdpa(
            query[row:row + 1, :, start:end],
            key[row:row + 1, :, start:end],
            value[row:row + 1, :, start:end],
            None,
            scaling,
            dropout=dropout,
            causal=True)
        out[row, start:end] = part[0].transpose(0, 1)
        return
    device = query.device
    rows = torch.tensor([s[0] for s in spans], device=device)
    starts = torch.tensor([s[1] for s in spans], device=device)
    lengths = torch.tensor([s[2] - s[1] for s in spans], device=device)
    steps = torch.arange(int(lengths.max()), device=device)
    valid = steps.unsqueeze(0) < lengths.unsqueeze(1)  # (n, L)
    positions = starts.unsqueeze(1) + torch.minimum(steps.unsqueeze(0), (lengths - 1).unsqueeze(1))
    row_index = rows.unsqueeze(1).expand_as(positions)
    # (n, L, heads, D) -> (n, heads, L, D)
    q, k, v = (t[row_index, :, positions].transpose(1, 2) for t in (query, key, value))
    part = attend_sdpa(q, k, v, None, scaling, dropout=dropout, causal=True)
    out[row_index[valid], positions[valid]] = part.transpose(1, 2)[valid]


def sequence_attention(query: torch.Tensor,
                       key: torch.Tensor,
                       value: torch.Tensor,
                       evict_at: torch.Tensor,
                       scaling: float,
                       state: ChunkedEviction,
                       dropout: float = 0.0) -> torch.Tensor:
    """Attention of a supervised forward under the decisions in ``evict_at``, one sequence at a time.

    A sequence is evicted from at its own chunk starts. Attending to it in those chunks needs one small mask per
    chunk, shared by all heads, and no copy of the keys it has not evicted yet. A batch of sequences of
    different lengths, padded or packed, has no common chunk starts, so each sequence gets its own call;
    attention is quadratic in the length of a sequence either way, and nothing is spent on padding. Positions
    outside every sequence get a zero output.

    Args:
        evict_at: ``(B, Hkv, T)`` in batch coordinates, as :func:`~swift.kv_evict.chunked.chunked_record` gives.

    Returns:
        ``(B, T, Hq, D)``.
    """
    length = query.shape[2]
    kwargs = dict(
        impl=state.impl,
        chunk=state.chunk,
        dropout=dropout,
        checkpoint_chunks=state.checkpoint_chunks,
        block_bytes=state.block_bytes,
        kernel=state.kernel)
    if len(state.spans) == 1:
        return replay_attention(query, key, value, evict_at, scaling, boundaries=state.boundaries(length), **kwargs)
    out = query.new_zeros((query.shape[0], length, query.shape[1], query.shape[3]))
    # Sequences that fit the cache evict nothing: plain causal attention, several sequences of similar length
    # in one call. A packed row of short sequences would otherwise cost one call per sequence and layer.
    plain = [span for span in state.spans if state.fits_cache(span[1], span[2])] if state.kernel == 'sdpa' else []
    for group in _length_groups(plain):
        _causal_group(query, key, value, out, group, scaling, dropout)
    plain = set(plain)
    for row, start, end in state.spans:
        if (row, start, end) in plain:
            continue
        part = replay_attention(
            query[row:row + 1, :, start:end],
            key[row:row + 1, :, start:end],
            value[row:row + 1, :, start:end],
            evict_at[row:row + 1, :, start:end] - start,
            scaling,
            boundaries=state.span_boundaries(end - start),
            **kwargs)
        out[row, start:end] = part[0]
    return out


# --------------------------------------------------------------------------------------------- registry
def _wrap(original: Callable) -> Callable:

    def kv_evict_attention(module, query, key, value, attention_mask, *args, **kwargs):
        state = kwargs.pop(KV_EVICT_KEY, None)
        if state is None:
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        if kwargs.get('sliding_window') is not None:
            raise NotImplementedError('The evicting cache does not support sliding-window attention layers')
        scaling = kwargs.get('scaling')
        if scaling is None:
            scaling = query.shape[-1]**-0.5
        layer_idx = getattr(module, 'layer_idx', None)
        if layer_idx is None:
            raise RuntimeError(f'{module.__class__.__name__} has no `layer_idx`; the evicting cache cannot tell '
                               'its attention layers apart')
        if isinstance(state, EvictingCache):
            return rollout_attention(state.layers[layer_idx], query, key, value, scaling), None
        if isinstance(state, ReplayBatch):
            dropout = kwargs.get('dropout', 0.0) if module.training else 0.0
            evict_at = state.layer(layer_idx, key.shape[1])
            out = replay_attention(
                query,
                key,
                value,
                evict_at,
                scaling,
                impl=state.impl,
                chunk=state.chunk,
                dropout=dropout,
                checkpoint_chunks=state.checkpoint_chunks,
                block_bytes=state.block_bytes,
                kernel=state.kernel)
            return out, None
        if isinstance(state, ChunkedEviction):
            # Training through the cache: the layer takes its own eviction decisions once per forward (a
            # layer recomputed for the backward pass finds them already there), then attends under them.
            state.consumed.add(layer_idx)
            evict_at = state.records.get(layer_idx)
            if evict_at is None:
                evict_at = chunked_record(query, key, value, state.cfg, scaling, state.spans, state.score_kernel,
                                          state.skip_last_token)
                state.records[layer_idx] = evict_at
            dropout = kwargs.get('dropout', 0.0) if module.training else 0.0
            return sequence_attention(query, key, value, evict_at, scaling, state, dropout), None
        raise TypeError(f'`{KV_EVICT_KEY}` must be an EvictingCache, a ReplayBatch or a ChunkedEviction, got '
                        f'{type(state).__name__}')

    setattr(kv_evict_attention, _WRAPPED, True)
    return kv_evict_attention


def install() -> None:
    """Wrap the registered attention functions. Safe to call repeatedly, before or after ms-swift prepares
    sequence parallelism."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    for name in ('sdpa', 'flash_attention_2', 'flash_attention_3', 'flash_attention_4'):
        origin = f'{name}_origin'
        target = origin if origin in ALL_ATTENTION_FUNCTIONS else name
        if target not in ALL_ATTENTION_FUNCTIONS:
            continue
        function = ALL_ATTENTION_FUNCTIONS[target]
        if not getattr(function, _WRAPPED, False):
            ALL_ATTENTION_FUNCTIONS[target] = _wrap(function)


def dummy_attention_mask(device) -> torch.Tensor:
    """A 4D mask the model passes through untouched. ``transformers`` returns a 4D mask as is, so it never
    builds its own ``T x T`` mask; the evicting attention functions ignore the value."""
    return torch.ones((1, 1, 1, 1), dtype=torch.bool, device=device)
