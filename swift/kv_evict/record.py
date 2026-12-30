# Copyright (c) ModelScope Contributors. All rights reserved.
"""The eviction record of a rollout and its batched form for the training forward."""
import hashlib
import numpy as np
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import NEVER


def hash_tokens(token_ids: Sequence[int]) -> str:
    """Hash of a token sequence, used to check that the trainer encodes exactly what the engine saw."""
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.detach().cpu().numpy()
    return hashlib.sha1(np.ascontiguousarray(np.asarray(token_ids, dtype=np.int64)).tobytes()).hexdigest()


@dataclass
class EvictionRecord:
    """Eviction times of one sequence, as recorded by the engine.

    Attributes:
        evict_at: ``(num_layers, num_kv_heads, num_tokens)`` int32 on the CPU. Entry ``[l, h, k]`` is the
            position of the first query that could not see token ``k`` in layer ``l`` and KV head ``h``, or
            :data:`~swift.kv_evict.config.NEVER`.
        token_hash: :func:`hash_tokens` of the tokens the engine processed (prompt and completion).
        num_tokens: Length of that sequence.
        source: ``rollout`` if the times are those of the sampling pass, ``trainer_chunked`` if they come from
            re-reading the sampled sequence in chunks (what keys_values' gradient pass does).
    """
    evict_at: torch.Tensor
    token_hash: str
    num_tokens: int
    cache_length: int = 0
    policy: str = ''
    source: str = 'rollout'

    def __deepcopy__(self, memo):
        # A record is never modified after the rollout, and samples are deep-copied several times per step.
        return self

    def __post_init__(self):
        if self.evict_at.dim() != 3 or self.evict_at.shape[-1] != self.num_tokens:
            raise ValueError(f'evict_at has shape {tuple(self.evict_at.shape)}, expected '
                             f'(layers, kv_heads, {self.num_tokens})')
        # Kept on the CPU: samples are pickled between the ranks of a sequence-parallel group, and a CUDA
        # tensor would be rebuilt on the sender's device in the receiving process. The engine creates the
        # tensor under `torch.inference_mode`; `build_replay_batch` copies it into ordinary tensors.
        if self.evict_at.device.type != 'cpu' or self.evict_at.dtype != torch.int32:
            self.evict_at = self.evict_at.detach().to(device='cpu', dtype=torch.int32)

    @property
    def num_evicted(self) -> int:
        return int((self.evict_at != NEVER).sum())

    def nbytes(self) -> int:
        return self.evict_at.numel() * self.evict_at.element_size()


class EvictionRecordMismatch(ValueError):
    """The trainer's token sequence differs from the one the engine processed."""


class ReplayBatch:
    """Eviction times of a collated batch, in the coordinates of the collated tensors.

    ``evict_at[b, l, h, k]`` is the index of the first query of row ``b`` that must not attend to key ``k``.
    The visibility rule of the training forward is ``k <= q < evict_at[b, l, h, k]``. Padding and packing are
    folded into the times: a padding token is evicted right after itself, and no time exceeds the end of the
    token's own sequence, so the model's ordinary attention mask is not needed.

    The object is passed to the model as the keyword :data:`~swift.kv_evict.config.KV_EVICT_KEY`. Every
    attention layer must pick it up; :meth:`check_consumed` raises if one did not.

    Args:
        evict_at: ``(B, num_layers, num_kv_heads, T)`` int32.
        impl: ``dense``, ``chunked`` or ``gather``, see :func:`swift.kv_evict.attention.replay_attention`.
        chunk: Query chunk of the ``chunked`` and ``gather`` implementations.
        checkpoint_chunks: Recompute each query chunk in the backward pass instead of keeping what it saved
            for autograd. ``None`` turns it on for sequences longer than 8192 tokens.
        kernel: ``sdpa`` (fast masked scaled dot product attention) or ``eager`` (the written-out reference).
    """

    def __init__(self,
                 evict_at: torch.Tensor,
                 impl: str = 'gather',
                 chunk: int = 1024,
                 checkpoint_chunks: Optional[bool] = None,
                 block_bytes: int = 2 * 2**30,
                 kernel: str = 'sdpa'):
        if evict_at.dim() != 4:
            raise ValueError(f'evict_at must be (B, layers, kv_heads, T), got {tuple(evict_at.shape)}')
        if impl not in ('dense', 'chunked', 'gather'):
            raise ValueError(f"replay_attn_impl must be 'dense', 'chunked' or 'gather', got {impl!r}")
        self.evict_at = evict_at
        self.impl = impl
        self.chunk = chunk
        if kernel not in ('sdpa', 'eager'):
            raise ValueError(f"replay_attn_kernel must be 'sdpa' or 'eager', got {kernel!r}")
        self.checkpoint_chunks = checkpoint_chunks
        self.block_bytes = block_bytes
        self.kernel = kernel
        self.consumed: Set[int] = set()
        # Hook for sequence parallelism: maps the number of local KV heads to the offset of the first one.
        self.head_offset_fn = None

    @property
    def num_layers(self) -> int:
        return self.evict_at.shape[1]

    @property
    def num_kv_heads(self) -> int:
        return self.evict_at.shape[2]

    def to(self, device) -> 'ReplayBatch':
        self.evict_at = self.evict_at.to(device)
        return self

    def layer(self, layer_idx: int, local_heads: int) -> torch.Tensor:
        """Eviction times of one layer for the KV heads this process holds: ``(B, local_heads, T)``."""
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f'The eviction record has {self.num_layers} layers; layer {layer_idx} was requested')
        self.consumed.add(layer_idx)
        heads = self.num_kv_heads
        if local_heads == heads:
            return self.evict_at[:, layer_idx]
        if heads % local_heads != 0 or self.head_offset_fn is None:
            raise ValueError(f'The eviction record has {heads} KV heads, the attention call has {local_heads}')
        offset = self.head_offset_fn(local_heads)
        return self.evict_at[:, layer_idx, offset:offset + local_heads]

    def begin_forward(self) -> None:
        self.consumed = set()

    def check_consumed(self, num_layers: Optional[int] = None) -> None:
        """Raise unless every attention layer applied the record in the forward that just ran."""
        expected = self.num_layers if num_layers is None else num_layers
        if len(self.consumed) != expected:
            missing = sorted(set(range(expected)) - self.consumed)
            raise RuntimeError(
                f'Eviction replay is on, but {len(missing)} of {expected} attention layers did not apply the '
                f'eviction record (first missing: {missing[:4]}). The model must run with `attn_impl` sdpa or '
                'flash_attention_2 and must pass its keyword arguments down to the attention function.')

    def slice_rows(self, start: int, end: int) -> 'ReplayBatch':
        out = ReplayBatch(self.evict_at[start:end], self.impl, self.chunk, self.checkpoint_chunks, self.block_bytes,
                          self.kernel)
        out.head_offset_fn = self.head_offset_fn
        return out


def sequence_spans(input_ids: torch.Tensor,
                   attention_mask: Optional[torch.Tensor] = None,
                   position_ids: Optional[torch.Tensor] = None,
                   padding_free: bool = False) -> List[Tuple[int, int, int]]:
    """Locate each sequence of a collated batch as ``(row, start, end)``.

    Without packing there is one sequence per row, delimited by ``attention_mask``. With packing
    (``padding_free``) the single row holds all sequences one after another, and a position id of 0 starts a
    new one.
    """
    batch, length = input_ids.shape[:2]
    spans = []
    if padding_free:
        if batch != 1 or position_ids is None:
            raise ValueError('A packed batch must be a single row with `position_ids`')
        pos = position_ids.reshape(-1)[:length]
        starts = (pos == 0).nonzero(as_tuple=True)[0].tolist()
        if not starts or starts[0] != 0:
            raise ValueError('A packed batch must start with position id 0')
        for start, end in zip(starts, starts[1:] + [length]):
            spans.append((0, start, end))
        return spans
    for row in range(batch):
        if attention_mask is None:
            spans.append((row, 0, length))
            continue
        nonzero = attention_mask[row].nonzero(as_tuple=True)[0]
        if nonzero.numel() == 0:
            raise ValueError(f'Row {row} of the batch is empty')
        start, end = int(nonzero[0]), int(nonzero[-1]) + 1
        if end - start != nonzero.numel():
            raise ValueError(f'Row {row} of the attention mask is not one contiguous span')
        spans.append((row, start, end))
    return spans


def build_replay_batch(records: Sequence[Optional[EvictionRecord]],
                       input_ids: torch.Tensor,
                       *,
                       attention_mask: Optional[torch.Tensor] = None,
                       position_ids: Optional[torch.Tensor] = None,
                       padding_free: bool = False,
                       device: Optional[torch.device] = None,
                       **replay_kwargs) -> ReplayBatch:
    """Lay the per-sequence records out in the coordinates of a collated batch.

    Raises:
        EvictionRecordMismatch: A sequence has no record, or its tokens are not the ones the engine processed.
            A record applied to other tokens would silently train a different function.
    """
    spans = sequence_spans(input_ids, attention_mask, position_ids, padding_free)
    if len(spans) != len(records):
        raise EvictionRecordMismatch(f'The batch holds {len(spans)} sequences but {len(records)} eviction records')
    if any(r is None for r in records):
        missing = [i for i, r in enumerate(records) if r is None]
        raise EvictionRecordMismatch(
            f'Eviction replay is on, but samples {missing} carry no eviction record. Rollouts must come from '
            'the evicting engine (`--kv_evict_policy`), or replay must be turned off (`--eviction_replay false`).')
    shapes = {tuple(r.evict_at.shape[:2]) for r in records}
    if len(shapes) != 1:
        raise EvictionRecordMismatch(f'Eviction records disagree on (layers, kv_heads): {sorted(shapes)}')
    layers, heads = shapes.pop()
    batch, length = input_ids.shape[:2]
    device = device if device is not None else input_ids.device
    ids_cpu = input_ids.detach().cpu()

    # Default: a token is visible to itself only. This is what padding gets.
    evict_at = (torch.arange(length, dtype=torch.int64) + 1).expand(batch, layers, heads, length).clone()
    for index, (record, (row, start, end)) in enumerate(zip(records, spans)):
        num = record.num_tokens
        if num > end - start:
            raise EvictionRecordMismatch(
                f'Sample {index}: the engine processed {num} tokens, the trainer encoded only {end - start}')
        seen = hash_tokens(ids_cpu[row, start:start + num])
        if seen != record.token_hash:
            raise EvictionRecordMismatch(
                f'Sample {index}: the first {num} tokens the trainer encoded are not the tokens the engine '
                'processed, so the eviction record does not line up with them. Check that rollout and training '
                'use the same template settings (system prompt, thinking switch, truncation).')
        times = record.evict_at.to(torch.int64)
        times = torch.where(times == NEVER, torch.full_like(times, end), times + start).clamp(max=end)
        evict_at[row, :, :, start:start + num] = times
        # Tokens the trainer appends after the rollout's last token stay visible to the end of the sequence.
        evict_at[row, :, :, start + num:end] = end
    return ReplayBatch(evict_at.to(torch.int32).to(device), **replay_kwargs)


def record_stats(records: Sequence[EvictionRecord]) -> Dict[str, Any]:
    """Size and eviction counts, for logging."""
    tokens = sum(r.num_tokens for r in records)
    return {
        'sequences': len(records),
        'tokens': tokens,
        'bytes': sum(r.nbytes() for r in records),
        'evicted_fraction': sum(r.num_evicted for r in records) / max(sum(r.evict_at.numel() for r in records), 1),
    }
