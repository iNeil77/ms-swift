# Copyright (c) ModelScope Contributors. All rights reserved.
"""Generation through the evicting cache: chunked prefill, token-by-token decode, eviction record."""
import inspect
import torch
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .attention import dummy_attention_mask, install
from .cache import EvictingCache
from .config import KV_EVICT_KEY, NEVER, EvictionConfig
from .record import EvictionRecord, hash_tokens


@dataclass
class GenerationResult:
    """One generated sequence.

    Attributes:
        token_ids: The sampled tokens, including a final stop token.
        logprobs: Log-probability of each sampled token under the distribution it was drawn from: the full
            softmax of the logits divided by the temperature, in float32.
        finish_reason: ``stop`` or ``length``.
        record: Eviction times of prompt and completion. The last sampled token is never fed to the model,
            so it carries :data:`~swift.kv_evict.config.NEVER`.
    """
    prompt_ids: List[int]
    token_ids: List[int]
    logprobs: List[float]
    finish_reason: str
    record: Optional[EvictionRecord] = None


def _base_model(model):
    getter = getattr(model, 'get_base_model', None)
    return getter() if callable(getter) else model


class EvictingGenerator:
    """Drives a causal LM through an :class:`~swift.kv_evict.cache.EvictingCache`.

    Args:
        model: A ``transformers`` decoder-only model (optionally wrapped by PEFT) whose attention goes through
            the attention registry (``attn_impl`` sdpa or flash).
        cfg: Eviction parameters.
    """

    def __init__(self, model, cfg: EvictionConfig):
        install()
        self.model = model
        self.cfg = cfg
        base = _base_model(model)
        self.num_layers = base.config.num_hidden_layers
        parameters = inspect.signature(base.forward).parameters
        if 'cache' not in parameters:
            raise NotImplementedError(
                f'{base.__class__.__name__}.forward has no `cache` argument; the evicting cache needs a '
                'transformers version with per-layer caches (5.x)')
        self._logits_to_keep = 'logits_to_keep' in parameters
        layer_types = getattr(base.config, 'layer_types', None)
        if layer_types is not None and any(t != 'full_attention' for t in layer_types):
            raise NotImplementedError('The evicting cache supports models with full-attention layers only')

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def new_cache(self, max_tokens: int) -> EvictingCache:
        return EvictingCache(self.cfg, self.num_layers, max_tokens)

    def _forward(self,
                 cache: EvictingCache,
                 input_ids: torch.Tensor,
                 start: torch.Tensor,
                 last_only: bool = True) -> torch.Tensor:
        """One model call. ``start`` holds the position of the first new token of each row."""
        positions = start.unsqueeze(1) + torch.arange(input_ids.shape[1], device=input_ids.device)
        kwargs = {
            'input_ids': input_ids,
            'position_ids': positions,
            'attention_mask': dummy_attention_mask(input_ids.device),
            'cache': cache,
            'use_cache': True,
            KV_EVICT_KEY: cache,
        }
        if last_only and self._logits_to_keep:
            kwargs['logits_to_keep'] = 1
        logits = self.model(**kwargs).logits
        return logits[:, -1] if last_only else logits

    def read(self,
             cache: EvictingCache,
             input_ids: torch.Tensor,
             done: int = 0,
             fill: int = 0,
             all_logits: bool = False) -> torch.Tensor:
        """Read ``input_ids`` (``(B, n)``, rows at the same position) into the cache in chunks.

        Returns the logits of the last position, or of all positions if ``all_logits``.
        """
        device = input_ids.device
        batch = input_ids.shape[0]
        offset, outputs = 0, []
        for size in self.cfg.chunk_sizes(input_ids.shape[1], done=done, fill=fill):
            start = torch.full((batch, ), done + offset, dtype=torch.long, device=device)
            logits = self._forward(cache, input_ids[:, offset:offset + size], start, last_only=not all_logits)
            if all_logits:
                outputs.append(logits.float())
            offset += size
        return torch.cat(outputs, dim=1) if all_logits else logits

    @staticmethod
    def sample(logits: torch.Tensor,
               temperature: float,
               generator: Optional[torch.Generator] = None,
               top_k: Optional[int] = None,
               top_p: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample one token per row and return it with its log-probability.

        The log-probability is that of the full softmax at the given temperature, which is the distribution
        the trainer models. ``top_k`` / ``top_p`` narrow what is sampled but not what is recorded, so they
        make the record inexact and are meant for evaluation only. A temperature of 0 is greedy.
        """
        logits = logits.float()
        if temperature is None or temperature <= 0:
            logp = torch.log_softmax(logits, dim=-1)
            tokens = logp.argmax(dim=-1)
        else:
            logp = torch.log_softmax(logits / temperature, dim=-1)
            probs = logp.exp()
            if top_k:
                kth = probs.topk(min(top_k, probs.shape[-1]), dim=-1).values[:, -1:]
                probs = probs.masked_fill(probs < kth, 0.0)
            if top_p is not None and top_p < 1.0:
                sorted_probs, order = probs.sort(dim=-1, descending=True)
                remove = sorted_probs.cumsum(dim=-1) - sorted_probs > top_p
                probs = probs.masked_fill(remove.scatter(-1, order, remove), 0.0)
            tokens = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        return tokens, logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def generate(self,
                 prompts: Sequence[Sequence[int]],
                 max_new_tokens: int,
                 temperature: float = 1.0,
                 *,
                 top_k: Optional[int] = None,
                 top_p: Optional[float] = None,
                 eos_token_ids: Sequence[int] = (),
                 stop_fn: Optional[Callable[[List[int]], bool]] = None,
                 generator: Optional[torch.Generator] = None,
                 share_prompt_prefill: bool = True,
                 record: bool = True,
                 return_cache: bool = False) -> List[GenerationResult]:
        """Generate one completion per prompt.

        Args:
            prompts: Token ids of each prompt. Rows may differ in length; no padding is used.
            eos_token_ids: Tokens that end a row.
            stop_fn: Called with the tokens a row has generated so far; a true return ends the row.
            share_prompt_prefill: Read identical prompts once and copy the cache state to their rows.
            record: Attach the eviction record to each result.
            return_cache: Keep the cache of the rows as they finish (in ``self.last_caches``), for inspection.
        """
        if not prompts:
            return []
        if max_new_tokens <= 0:
            raise ValueError('max_new_tokens must be positive')
        device = self.device
        eos = set(int(t) for t in eos_token_ids)
        prompts = [list(map(int, p)) for p in prompts]
        if any(len(p) == 0 for p in prompts):
            raise ValueError('Prompts must not be empty')
        max_tokens = max(len(p) for p in prompts) + max_new_tokens

        # ---- prefill, once per distinct prompt
        groups: Dict[Tuple[int, ...], List[int]] = {}
        for row, prompt in enumerate(prompts):
            key = tuple(prompt) if share_prompt_prefill else (row, )
            groups.setdefault(key, []).append(row)
        cache, logits_parts, order = None, [], []
        for rows in groups.values():
            prompt = prompts[rows[0]]
            group_cache = self.new_cache(max_tokens)
            ids = torch.tensor([prompt], dtype=torch.long, device=device)
            logits = self.read(group_cache, ids)
            if len(rows) > 1:
                group_cache.select_rows(torch.zeros(len(rows), dtype=torch.long, device=device))
                logits = logits.expand(len(rows), -1)
            logits_parts.append(logits.float())
            order.extend(rows)
            if cache is None:
                cache = group_cache
            else:
                cache.append_rows(group_cache)
                del group_cache
        logits = torch.cat(logits_parts, dim=0)
        del logits_parts

        # ---- decode, one token per step; finished rows leave the batch
        active = list(order)  # request index of each cache row
        tokens_out: List[List[int]] = [[] for _ in prompts]
        logps_out: List[List[float]] = [[] for _ in prompts]
        results: List[Optional[GenerationResult]] = [None] * len(prompts)
        self.last_caches = {} if return_cache else None
        step_tokens, step_logps = [], []

        def flush():
            # Move the buffered steps to the host in one transfer.
            if not step_tokens:
                return
            toks = torch.stack([t for t, _ in step_tokens], dim=0).tolist()
            lps = torch.stack(step_logps, dim=0).tolist()
            for (_, rows), tok_row, lp_row in zip(step_tokens, toks, lps):
                for row, tok, lp in zip(rows, tok_row, lp_row):
                    tokens_out[row].append(tok)
                    logps_out[row].append(lp)
            step_tokens.clear()
            step_logps.clear()

        for step in range(max_new_tokens):
            tokens, logp = self.sample(logits, temperature, generator, top_k, top_p)
            step_tokens.append((tokens, list(active)))
            step_logps.append(logp)
            flush()
            last_step = step == max_new_tokens - 1
            finished = []
            for index, row in enumerate(active):
                token = tokens_out[row][-1]
                stop = token in eos or (stop_fn is not None and stop_fn(tokens_out[row]))
                if stop or last_step:
                    finished.append(index)
                    evict = None
                    if record:
                        length = len(prompts[row]) + len(tokens_out[row])
                        times = cache.eviction_record(index, length - 1)
                        pad = torch.full((*times.shape[:2], 1), NEVER, dtype=times.dtype, device=times.device)
                        evict = EvictionRecord(
                            evict_at=torch.cat([times, pad], dim=-1).cpu(),
                            token_hash=hash_tokens(prompts[row] + tokens_out[row]),
                            num_tokens=length,
                            cache_length=self.cfg.cache_length,
                            policy=self.cfg.policy)
                    if return_cache:
                        self.last_caches[row] = cache.state_summary(index)
                    results[row] = GenerationResult(prompts[row], tokens_out[row], logps_out[row],
                                                    'stop' if stop else 'length', evict)
            if len(finished) == len(active):
                break
            if finished:
                keep = [i for i in range(len(active)) if i not in set(finished)]
                keep_idx = torch.tensor(keep, dtype=torch.long, device=device)
                cache.select_rows(keep_idx)
                tokens = tokens.index_select(0, keep_idx)
                active = [active[i] for i in keep]
            logits = self._forward(cache, tokens.unsqueeze(1), cache.pos).float()
        return results

    @torch.no_grad()
    def reread(self,
               token_ids: Sequence[int],
               prompt_len: int,
               temperature: float = 1.0) -> Tuple[List[float], EvictionRecord]:
        """Read a finished sequence through the cache in chunks, as keys_values' gradient pass does.

        Evictions then happen once per chunk rather than after every token, so over the completion the
        record differs from the rollout's and the log-probs differ from the sampling log-probs. As in
        keys_values, the final token is a target only and is not read.

        Returns:
            Log-probabilities of ``token_ids[prompt_len:]`` and the eviction record of the chunked pass (the
            final token carries :data:`~swift.kv_evict.config.NEVER`).
        """
        device = self.device
        token_ids = list(map(int, token_ids))
        if not 0 < prompt_len < len(token_ids):
            raise ValueError(f'prompt_len must be in (0, {len(token_ids)}), got {prompt_len}')
        ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        cache = self.new_cache(len(token_ids))
        logits = self.read(cache, ids[:, :-1], all_logits=True)[0]
        if temperature and temperature > 0:
            logits = logits / temperature
        logp = torch.log_softmax(logits[prompt_len - 1:], dim=-1)
        targets = ids[0, prompt_len:]
        logps = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).tolist()
        times = cache.eviction_record(0, len(token_ids) - 1)
        pad = torch.full((*times.shape[:2], 1), NEVER, dtype=times.dtype, device=times.device)
        record = EvictionRecord(
            evict_at=torch.cat([times, pad], dim=-1).cpu(),
            token_hash=hash_tokens(token_ids),
            num_tokens=len(token_ids),
            cache_length=self.cfg.cache_length,
            policy=self.cfg.policy,
            source='trainer_chunked')
        return logps, record
