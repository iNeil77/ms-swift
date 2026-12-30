# Copyright (c) ModelScope Contributors. All rights reserved.
"""A bounded KV cache with eviction, as a ``transformers`` cache.

Each attention layer owns K slots of keys and values per sequence and KV head. Once the slots are full, every
new token overwrites a slot chosen by the policy. The layer also records, for every token, the position of the
first query that could no longer see it (its *eviction time*). The training forward replays these times as an
attention mask, see :mod:`swift.kv_evict.attention`.

Order of operations per model call, as in keys_values (``DefaultKVCache.forward``):

1. ``update`` writes the new tokens into the slots chosen from the scores of the previous call;
2. the attention function attends over the buffer;
3. ``post_attention`` adds the attention each slot received to its score.

keys_values chooses the slots for the next call at the end of step 3. Scores do not change between that point
and the next write, so the choice is made here at the start of step 1 instead, when the number of slots needed
is known (a single ``argmin`` per decoded token rather than a full sort).
"""
import torch
from transformers.cache_utils import Cache, CacheLayerMixin
from typing import Any, Dict, List, Optional, Tuple

from .config import NEVER, EvictionConfig


def _gather_slots(buffer: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``buffer[b, h, index[b, h, j]]`` for a ``(B, H, K, D)`` buffer and a ``(B, H, n)`` index."""
    return buffer.gather(2, index.unsqueeze(-1).expand(-1, -1, -1, buffer.shape[-1]))


def _scatter_slots(buffer: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> None:
    buffer.scatter_(2, index.unsqueeze(-1).expand(-1, -1, -1, buffer.shape[-1]), src)


def unsorted_lowest(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` lowest scores along the last dimension, in the order
    ``scores.topk(k, largest=False, sorted=False)`` returns them on CUDA.

    That order is not part of the ``torch`` interface, and keys_values depends on it: with ``max_chunk_size`` it
    evicts the first entries of this list. The CUDA kernel finds the ``k``-th lowest value, then emits the
    entries below it in index order, then entries equal to it in index order. Written out here so that the
    result does not depend on the device or the ``torch`` version.
    """
    ranked = scores.argsort(dim=-1, stable=True)[..., :k]
    values = scores.gather(-1, ranked)
    ties = values == values[..., -1:]
    order = (ranked + ties * scores.shape[-1]).argsort(dim=-1)
    return ranked.gather(-1, order)


class EvictingLayer(CacheLayerMixin):
    """Fixed-capacity cache of one attention layer.

    State, for batch size B, H KV heads and K slots:

    - ``keys``, ``values``: ``(B, H, K, D)``. Keys are stored as the model passes them, i.e. after RoPE, so a
      retained token keeps its original position.
    - ``slot_pos``: ``(B, H, K)`` token position held by each slot, -1 for an empty slot.
    - ``fill``, ``pos``: ``(B,)`` occupied slots and tokens processed. Rows are independent, so sequences with
      different prompt lengths can be decoded in one batch.
    - ``scores`` (score policies): ``(B, H, K)`` float32 accumulated attention per slot.
    - ``evict_at``: ``(B, H, max_tokens + 1)`` int32 eviction time per token; the last column is scratch.
    """

    is_compileable = False
    is_croppable = False

    def __init__(self, cfg: EvictionConfig, layer_idx: int, max_tokens: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.max_tokens = max_tokens
        self.slot_pos: Optional[torch.Tensor] = None
        self.fill: Optional[torch.Tensor] = None
        self.pos: Optional[torch.Tensor] = None
        self.scores: Optional[torch.Tensor] = None
        self.v_norm: Optional[torch.Tensor] = None
        self.evict_at: Optional[torch.Tensor] = None
        self.next_grace_pos: Optional[torch.Tensor] = None
        self.use_initial_rule: Optional[torch.Tensor] = None
        self.prefill_length: Optional[torch.Tensor] = None
        self.next_position: Optional[torch.Tensor] = None
        # Victims fixed for the current block when ``evict_every > 1``: ``(B, H, evict_every)`` and, per row,
        # how many of them have been used.
        self.block_victims: Optional[torch.Tensor] = None
        self.block_used: Optional[torch.Tensor] = None
        # Host-side copies of facts about the rows, so that a decode step needs no device synchronisation.
        self._started = False
        self._all_full = False
        self._initial_rule_pending = False
        #: Largest number of occupied slots over the rows; the attention function reads only these.
        self.max_fill = 0
        # Set by ``update`` for the attention function.
        self.last_num = 0
        self.last_was_prefill = False
        self.last_query_pos: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ transformers cache layer interface
    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        cfg = self.cfg
        batch, heads, _, head_dim = key_states.shape
        slots = cfg.cache_length
        device = key_states.device
        self.device = device
        self.keys = torch.zeros((batch, heads, slots, head_dim), dtype=key_states.dtype, device=device)
        self.values = torch.zeros((batch, heads, slots, head_dim), dtype=value_states.dtype, device=device)
        self.slot_pos = torch.full((batch, heads, slots), -1, dtype=torch.long, device=device)
        self.fill = torch.zeros(batch, dtype=torch.long, device=device)
        self.pos = torch.zeros(batch, dtype=torch.long, device=device)
        self.evict_at = torch.full((batch, heads, self.max_tokens + 1), NEVER, dtype=torch.int32, device=device)
        if cfg.is_score_policy:
            self.scores = torch.zeros((batch, heads, slots), dtype=torch.float32, device=device)
            self.next_grace_pos = torch.full((batch, ), slots - cfg.grace_period, dtype=torch.long, device=device)
            self.use_initial_rule = torch.zeros(batch, dtype=torch.bool, device=device)
            self.prefill_length = torch.zeros(batch, dtype=torch.long, device=device)
            if cfg.policy == 'h2o_vlen':
                self.v_norm = torch.zeros((batch, heads, slots), dtype=torch.float32, device=device)
            if cfg.evict_every > 1:
                self.block_victims = torch.zeros((batch, heads, cfg.evict_every), dtype=torch.long, device=device)
                self.block_used = torch.full((batch, ), cfg.evict_every, dtype=torch.long, device=device)
        else:
            self.next_position = torch.zeros(batch, dtype=torch.long, device=device)
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args,
               **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write the new tokens into the cache and return the buffers to attend over.

        The model passes its layer kwargs as ``kwargs['kwargs']``; ``position_ids`` (``(B, n)``) must be among
        them and must continue each row's sequence.
        """
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        layer_kwargs = kwargs.get('kwargs') or {}
        position_ids = layer_kwargs.get('position_ids')
        batch, _, num, _ = key_states.shape
        if batch != self.fill.shape[0]:
            raise ValueError(f'The cache holds {self.fill.shape[0]} sequences, but the model was called with {batch}')
        if position_ids is None:
            raise ValueError('The evicting cache needs explicit `position_ids` in the model call')
        expected = self.pos.unsqueeze(1) + torch.arange(num, device=self.device)
        if self.layer_idx == 0:
            # All layers share positions, so the first one checks them for the whole cache.
            if position_ids.shape[0] == 1 and batch > 1:
                position_ids = position_ids.expand(batch, -1)
            if not torch.equal(position_ids.to(self.device), expected):
                raise ValueError('`position_ids` must continue the cached sequence of every row: expected '
                                 f'{expected[:, 0].tolist()}..., got {position_ids[:, 0].tolist()}...')
            if int(self.pos.max()) + num > self.max_tokens:
                raise ValueError(f'The eviction record holds {self.max_tokens} tokens; the sequence is longer')

        if not self._started:
            self._prefill(key_states, value_states)
            self._started = True
            self.last_was_prefill = True
        else:
            self._forward(key_states, value_states)
            self.last_was_prefill = False
        self.last_num = num
        self.last_query_pos = expected
        self.pos = self.pos + num
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        return self.cfg.cache_length, 0

    def get_seq_length(self) -> int:
        """Tokens processed (not slots occupied), so that generation continues from the right position."""
        if not self.is_initialized:
            return 0
        return int(self.pos.max())

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.keys = self.values = None
        self.is_initialized = False

    # ------------------------------------------------------------------ writes
    def _prefill(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """First call: the tokens take slots 0..n-1. The attention of this call gives no scores (keys_values
        gets no attention weights from its prefill kernel), so scores start at zero."""
        cfg = self.cfg
        slots = cfg.cache_length
        num = key.shape[2]
        if num > slots:
            raise ValueError(f'The first chunk has {num} tokens, the cache has {slots} slots')
        self.keys[:, :, :num] = key
        self.values[:, :, :num] = value
        self.slot_pos[:, :, :num] = torch.arange(num, device=self.device)
        self.fill.fill_(num)
        self.max_fill = num
        self._all_full = num == slots
        if cfg.is_score_policy:
            self._initial_rule_pending = num == slots
            self.use_initial_rule.fill_(num == slots)
            self.prefill_length.fill_(num)
            if self.v_norm is not None:
                self.v_norm[:, :, :num] = torch.linalg.vector_norm(value.float(), dim=-1)
        else:
            self.next_position.fill_(num if num < slots else cfg.init_grace_tokens)

    def _record_evictions(self, slots_evicted: torch.Tensor, row_mask: torch.Tensor) -> None:
        """Set the eviction time of the tokens held by ``slots_evicted`` (``(B, H, n)``) to the position of the
        first query of this call, for the rows in ``row_mask``. Victims are overwritten before the first query
        of the call, so none of its queries sees them."""
        old_pos = self.slot_pos.gather(-1, slots_evicted)
        valid = row_mask.view(-1, 1, 1) & (old_pos >= 0)
        old_pos = torch.where(valid, old_pos, torch.full_like(old_pos, self.max_tokens))
        times = self.pos.to(torch.int32).view(-1, 1, 1).expand_as(old_pos)
        self.evict_at.scatter_(-1, old_pos, times)

    def _forward(self, key: torch.Tensor, value: torch.Tensor) -> None:
        cfg = self.cfg
        slots = cfg.cache_length
        batch, heads, num, _ = key.shape
        device = self.device
        full = self.fill == slots
        if num > cfg.max_forward_length:
            raise ValueError(f'A chunk of {num} tokens exceeds what the cache accepts ({cfg.max_forward_length})')
        if num > 1 and not self._all_full and not bool((self.fill == self.fill[0]).all()):
            raise ValueError('Chunks of more than one token need the same fill level in every row')
        any_full = self._all_full or bool(full.any())
        steps = torch.arange(num, device=device)
        new_pos = (self.pos.unsqueeze(1) + steps).unsqueeze(1).expand(batch, heads, num)

        if not cfg.is_score_policy:
            # lastrec: a ring over the slots after the pinned prefix; the same slots for every head.
            start = cfg.init_grace_tokens
            current = torch.where(full, self.next_position, self.fill)
            raw = current.unsqueeze(1) + steps
            ring = torch.where(raw < slots, raw, start + (raw - slots) % (slots - start))
            dst_new = ring.unsqueeze(1).expand(batch, heads, num)
            self._record_evictions(dst_new, torch.ones_like(full))
            _scatter_slots(self.keys, dst_new, key)
            _scatter_slots(self.values, dst_new, value)
            self.slot_pos.scatter_(-1, dst_new, new_pos)
            last = ring[:, -1] + 1
            self.next_position = torch.where(last >= slots, torch.full_like(last, start), last)
            if not self._all_full:
                self.fill = torch.clamp(self.fill + num, max=slots)
                self._refresh_fill_flags()
            return

        grace = cfg.grace_period
        if not self._all_full and bool((~full & (self.fill + num > slots)).any()):
            raise ValueError('A chunk must not straddle the point where the cache becomes full')
        free = (self.fill.unsqueeze(1) + steps).clamp(max=slots - 1).unsqueeze(1).expand(batch, heads, num)
        full3 = full.view(-1, 1, 1)
        if any_full:
            index = self._select_victims(num, full)
            self._record_evictions(index, full)
        else:
            index = free
        v_norm_new = torch.linalg.vector_norm(value.float(), dim=-1) if self.v_norm is not None else None
        zeros = torch.zeros((batch, heads, num), dtype=torch.float32, device=device)

        if grace == 0:
            dst_new = torch.where(full3, index, free)
            _scatter_slots(self.keys, dst_new, key)
            _scatter_slots(self.values, dst_new, value)
            self.slot_pos.scatter_(-1, dst_new, new_pos)
            self.scores.scatter_(-1, dst_new, zeros)
            if v_norm_new is not None:
                self.v_norm.scatter_(-1, dst_new, v_norm_new)
        else:
            # The last `grace` slots are a ring holding the most recent tokens. The oldest `num2` of them move
            # to the victim slots, and the new tokens take their place. If the chunk is longer than the ring,
            # its first `num1` tokens go straight to victim slots.
            num2 = min(num, grace)
            num1 = num - num2
            prefix = slots - grace
            ring = prefix + (self.next_grace_pos.unsqueeze(1) - prefix + torch.arange(num2, device=device)) % grace
            ring3 = ring.unsqueeze(1).expand(batch, heads, num2)
            # Rows that are still filling make no move: their source and destination coincide.
            moved_dst = torch.where(full3, index[..., :num2], ring3)
            _scatter_slots(self.keys, moved_dst, _gather_slots(self.keys, ring3))
            _scatter_slots(self.values, moved_dst, _gather_slots(self.values, ring3))
            self.slot_pos.scatter_(-1, moved_dst, self.slot_pos.gather(-1, ring3))
            self.scores.scatter_(-1, moved_dst, self.scores.gather(-1, ring3))
            if v_norm_new is not None:
                self.v_norm.scatter_(-1, moved_dst, self.v_norm.gather(-1, ring3))
            dst_new = torch.where(full3, torch.cat([index[..., num2:], ring3], dim=-1), free)
            _scatter_slots(self.keys, dst_new, key)
            _scatter_slots(self.values, dst_new, value)
            self.slot_pos.scatter_(-1, dst_new, new_pos)
            if cfg.score_reset == 'reset':
                new_scores = zeros
            else:
                # keys_values as shipped: the score of a grace slot survives the overwrite, so the new token
                # starts from what the previous occupants of that slot collected.
                inherits = full3 & (steps >= num1).view(1, 1, -1)
                new_scores = torch.where(inherits, self.scores.gather(-1, dst_new), zeros)
            self.scores.scatter_(-1, dst_new, new_scores)
            if v_norm_new is not None:
                self.v_norm.scatter_(-1, dst_new, v_norm_new)
            if num1 == 0:
                advanced = (self.next_grace_pos - prefix + num) % grace + prefix
                self.next_grace_pos = torch.where(full, advanced, self.next_grace_pos)

        if self._initial_rule_pending:
            self.use_initial_rule = self.use_initial_rule & ~full
            self._initial_rule_pending = bool(self.use_initial_rule.any())
        if not self._all_full:
            self.fill = torch.where(full, self.fill, self.fill + num)
            self._refresh_fill_flags()

    def _refresh_fill_flags(self) -> None:
        low, high = torch.aminmax(self.fill)
        self.max_fill = int(high)
        self._all_full = int(low) == self.cfg.cache_length

    # ------------------------------------------------------------------ policy
    def _effective_scores(self) -> torch.Tensor:
        """Scores the victims are ranked by: ``(B, H, K - grace)``; the grace ring is never ranked."""
        cfg = self.cfg
        limit = cfg.cache_length - cfg.grace_period
        scores = self.scores[..., :limit]
        if cfg.normalize_scores:
            token_pos = torch.maximum(self.slot_pos[..., :limit], (self.prefill_length - 1).view(-1, 1, 1))
            scores = scores / (self.pos.view(-1, 1, 1) - token_pos).to(torch.float32)
        return scores

    def _rank_victims(self, num: int) -> torch.Tensor:
        """The ``num`` slots to evict: those with the lowest score, lowest first, ties going to the lower slot
        index. With ``max_chunk_size``, the first ``num`` of keys_values' unsorted top-k instead."""
        scores = self._effective_scores()
        top = self.cfg.max_chunk_size
        if top is not None:
            return unsorted_lowest(scores, min(top, scores.shape[-1]))[..., :num]
        if num == 1:
            return scores.argmin(dim=-1, keepdim=True)
        return scores.argsort(dim=-1, stable=True)[..., :num]

    def _select_victims(self, num: int, full: torch.Tensor) -> torch.Tensor:
        """Victim slots ``(B, H, num)``; meaningful for the rows in ``full`` only."""
        cfg = self.cfg
        slots = cfg.cache_length
        if cfg.evict_every > 1 and num == 1:
            # Block eviction: a row fixes the victims of a block at the block's first token and then
            # overwrites them one per token. The state is per row, so a row's decisions do not depend on
            # the other rows of the batch.
            starts = full & (self.block_used >= cfg.evict_every)
            if bool(starts.any()):
                ranked = self._rank_victims(cfg.evict_every)
                self.block_victims = torch.where(starts.view(-1, 1, 1), ranked, self.block_victims)
                self.block_used = torch.where(starts, torch.zeros_like(self.block_used), self.block_used)
            used = self.block_used.clamp(max=cfg.evict_every - 1)
            index = self.block_victims.gather(-1, used.view(-1, 1, 1).expand(-1, self.block_victims.shape[1], 1))
            self.block_used = torch.where(full, self.block_used + 1, self.block_used)
        else:
            if self.block_used is not None:
                self.block_used.fill_(cfg.evict_every)
            index = self._rank_victims(num)
        if self._initial_rule_pending:
            num_keep = min(int(cfg.keep_initial_fraction * slots), slots - num)
            if num_keep + num > slots - cfg.grace_period:
                raise ValueError('The first eviction after a full prefill would overwrite the grace ring; use a '
                                 'smaller prefill chunk, grace period or keep_initial_fraction')
            initial = torch.arange(num_keep, num_keep + num, device=self.device).view(1, 1, -1).expand_as(index)
            index = torch.where(self.use_initial_rule.view(-1, 1, 1), initial, index)
        return index

    def post_attention(self, weights: Optional[torch.Tensor]) -> None:
        """Add the attention each slot received in the last call to its score.

        Args:
            weights: ``(B, H, max_fill)`` float32 attention weights, summed over the queries of the call and
                averaged over the query heads of each KV head. ``None`` after the first call of a sequence.
        """
        if not self.cfg.is_score_policy or weights is None:
            return
        used = weights.shape[-1]
        if self.v_norm is not None:
            weighted = self.v_norm[..., :used] * weights
            weights = weighted / weighted.sum(dim=-1, keepdim=True) * self.last_num
        self.scores[..., :used] += weights

    # ------------------------------------------------------------------ batch manipulation
    _ROW_TENSORS = ('keys', 'values', 'slot_pos', 'fill', 'pos', 'scores', 'v_norm', 'evict_at', 'next_grace_pos',
                    'use_initial_rule', 'prefill_length', 'next_position', 'block_victims', 'block_used')

    def select_rows(self, index: torch.Tensor) -> None:
        """Keep the rows in ``index`` (with repetition), e.g. to copy one prefilled prompt to a group or to
        drop finished rows."""
        if not self.is_initialized:
            return
        index = index.to(self.device)
        for name in self._ROW_TENSORS:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.index_select(0, index))

    def append_rows(self, other: 'EvictingLayer') -> None:
        """Append the rows of ``other`` (same configuration, both past their first call)."""
        if not (self._started and other._started):
            raise ValueError('Only caches that have read a first chunk can be batched')
        for name in self._ROW_TENSORS:
            mine, theirs = getattr(self, name), getattr(other, name)
            if mine is not None:
                setattr(self, name, torch.cat([mine, theirs.to(self.device)], dim=0))
        self._all_full = self._all_full and other._all_full
        self.max_fill = max(self.max_fill, other.max_fill)
        self._initial_rule_pending = self._initial_rule_pending or other._initial_rule_pending

    def survivors(self, row: int) -> torch.Tensor:
        """Sorted token positions currently held for ``row``: ``(H, fill)``."""
        fill = int(self.fill[row])
        occupied = self.slot_pos[row]
        occupied = occupied.masked_fill(occupied < 0, self.max_tokens + 1)
        return occupied.sort(dim=-1).values[:, :fill]


class EvictingCache(Cache):
    """A ``transformers`` cache whose layers are :class:`EvictingLayer`.

    Args:
        cfg: Eviction parameters, shared by all layers.
        num_layers: Number of attention layers of the model.
        max_tokens: Longest sequence (prompt and completion) the eviction record must hold.
    """

    def __init__(self, cfg: EvictionConfig, num_layers: int, max_tokens: int):
        super().__init__(layers=[EvictingLayer(cfg, i, max_tokens) for i in range(num_layers)])
        self.cfg = cfg
        self.max_tokens = max_tokens

    # Decoder models call these while preparing masks and positions.
    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> Tuple[int, int]:
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    @property
    def batch_size(self) -> int:
        return int(self.layers[0].fill.shape[0])

    @property
    def pos(self) -> torch.Tensor:
        """Tokens processed per row, ``(B,)``."""
        return self.layers[0].pos

    @property
    def fill(self) -> torch.Tensor:
        return self.layers[0].fill

    def select_rows(self, index: torch.Tensor) -> None:
        for layer in self.layers:
            layer.select_rows(index)

    def append_rows(self, other: 'EvictingCache') -> None:
        for mine, theirs in zip(self.layers, other.layers):
            mine.append_rows(theirs)

    def eviction_record(self, row: int, length: Optional[int] = None) -> torch.Tensor:
        """Eviction times of the first ``length`` tokens of ``row``: ``(num_layers, H, length)`` int32, with
        :data:`NEVER` for tokens still in the cache."""
        if length is None:
            length = int(self.pos[row])
        return torch.stack([layer.evict_at[row, :, :length] for layer in self.layers], dim=0)

    def state_summary(self, row: int = 0) -> Dict[str, Any]:
        """Survivor sets and scores per layer, for comparisons against a reference."""
        out: Dict[str, List[Any]] = {'survivors': [], 'scores': []}
        for layer in self.layers:
            out['survivors'].append(layer.survivors(row).cpu())
            if layer.scores is not None:
                order = layer.slot_pos[row].masked_fill(layer.slot_pos[row] < 0, self.max_tokens + 1).argsort(-1)
                fill = int(layer.fill[row])
                out['scores'].append(layer.scores[row].gather(-1, order)[:, :fill].cpu())
        return out
