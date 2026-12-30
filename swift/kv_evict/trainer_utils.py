# Copyright (c) ModelScope Contributors. All rights reserved.
"""Helpers for trainers that replay eviction records in their forward passes."""
import torch
from typing import Any, Dict, Optional, Tuple

from .attention import dummy_attention_mask, install
from .chunked import ChunkedEviction
from .config import KV_EVICT_KEY, EvictionConfig
from .record import ReplayBatch, sequence_spans


def sp_head_offset(local_heads: int) -> int:
    """First KV head held by this rank after the Ulysses all-to-all, which gives rank ``r`` the heads
    ``r * local_heads`` to ``(r + 1) * local_heads - 1``."""
    from swift.sequence_parallel import sequence_parallel
    return sequence_parallel.sp_rank * local_heads


def check_sequence_parallel_supported() -> None:
    """Replay needs every query of a sequence on one rank per head, which Ulysses gives and ring attention
    does not (its flash kernel takes no arbitrary mask)."""
    from swift.sequence_parallel import sequence_parallel
    if not sequence_parallel.enabled():
        return
    if (sequence_parallel.rp_world_size or 1) > 1:
        raise NotImplementedError(
            f'Eviction replay does not support ring attention. sequence_parallel_size={sequence_parallel.world_size} '
            f'is split into Ulysses x ring = {sequence_parallel.sp_world_size} x {sequence_parallel.rp_world_size} '
            f'because the model has {sequence_parallel.num_heads} KV heads and Ulysses can use at most '
            'gcd(KV heads, sequence_parallel_size) ranks. Use a sequence_parallel_size that divides the number of '
            'KV heads.')


def replay_forward_inputs(model_inputs: Dict[str, Any], required: bool) -> Tuple[Dict[str, Any], Optional[ReplayBatch]]:
    """Prepare the model inputs of one forward under eviction replay.

    The record carries all visibility information, including padding and packing, so the model's own attention
    mask is replaced by a placeholder that ``transformers`` passes through. This also keeps it from building a
    ``T x T`` mask.

    Args:
        required: Raise if the batch carries no record. A forward without it would be dense while the samples
            came from the evicting cache.

    Returns:
        The inputs to call the model with, and the record (to check afterwards that every layer used it).
    """
    replay = model_inputs.get(KV_EVICT_KEY)
    if replay is None:
        if required:
            raise RuntimeError('Eviction replay is on, but this batch carries no eviction record. Every forward '
                               'that scores sampled tokens must use the record of their rollout.')
        return model_inputs, None
    install()
    inputs = dict(model_inputs)
    inputs['attention_mask'] = dummy_attention_mask(model_inputs['input_ids'].device)
    replay.begin_forward()
    return inputs, replay


def replay_gap_metrics(trainer_logps: torch.Tensor, rollout_logps: torch.Tensor,
                       completion_mask: torch.Tensor) -> Dict[str, float]:
    """How far the trainer's log-probs at the rollout weights are from the sampling log-probs.

    Returns:
        ``abs_gap``: mean absolute log-ratio over completion tokens; ``max_gap``: its maximum; ``kl``: the
        estimate ``E[log mu - log pi_old]`` of KL(rollout || trainer) on the sampled tokens.
    """
    mask = completion_mask.bool()
    count = mask.sum().clamp(min=1)
    diff = (trainer_logps.float() - rollout_logps.float()).masked_fill(~mask, 0.0)
    return {
        'abs_gap': (diff.abs().sum() / count).item(),
        'max_gap': diff.abs().max().item(),
        'kl': (-diff.sum() / count).item(),
    }


def chunked_eviction_inputs(inputs: Dict[str, Any],
                            cfg: EvictionConfig,
                            *,
                            position_ids: Optional[torch.Tensor] = None,
                            padding_free: bool = False,
                            score_kernel: str = 'eager',
                            **replay_kwargs) -> ChunkedEviction:
    """Turn the inputs of a supervised forward into a forward through the evicting cache, in place.

    Each sequence of the batch is read in chunks with eviction between them, inside the model's attention
    layers. The layers need to know where the sequences are, so the batch's attention mask (or the position ids
    of a packed batch) is turned into spans and replaced by a placeholder; padding takes no part in any
    sequence's cache.

    Returns:
        The per-batch state, whose ``check_consumed`` must be called after the forward.
    """
    if 'input_ids' not in inputs:
        raise NotImplementedError('Training through the evicting cache needs token inputs (text-only models)')
    install()
    input_ids = inputs['input_ids']
    spans = sequence_spans(input_ids, inputs.get('attention_mask'), position_ids, padding_free=padding_free)
    # `tf32` is the written-out kernel with another matrix product, which the configuration carries.
    state = ChunkedEviction(cfg, spans, score_kernel='sdpa' if score_kernel == 'sdpa' else 'eager', **replay_kwargs)
    state.begin_forward()
    inputs[KV_EVICT_KEY] = state
    inputs['attention_mask'] = dummy_attention_mask(input_ids.device)
    return state
