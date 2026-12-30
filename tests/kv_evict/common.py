"""Shared helpers for the evicting-cache tests: small random models and a loop-based policy reference."""
import math
import numpy as np
import torch

from swift.kv_evict import KV_EVICT_KEY, NEVER, EvictionConfig, build_replay_batch, dummy_attention_mask


def tiny_model(family: str = 'qwen3', dtype=torch.float32, seed: int = 0, layers: int = 3, sharpen: float = 6.0):
    """A small random decoder with grouped-query attention (8 query heads on 2 KV heads).

    Random weights give almost uniform attention, under which eviction barely changes the output; the query
    and key projections are scaled up so that heads are selective.
    """
    torch.manual_seed(seed)
    common = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=4096)
    if family == 'qwen3':
        from transformers import Qwen3Config, Qwen3ForCausalLM
        model = Qwen3ForCausalLM(Qwen3Config(head_dim=8, **common))
    elif family == 'llama':
        from transformers import LlamaConfig, LlamaForCausalLM
        model = LlamaForCausalLM(LlamaConfig(**common))
    elif family == 'granite':
        from transformers import GraniteConfig, GraniteForCausalLM

        # Granite scales attention logits by a configured constant instead of 1/sqrt(head_dim).
        model = GraniteForCausalLM(GraniteConfig(attention_multiplier=0.25, logits_scaling=2.0, **common))
    else:
        raise ValueError(family)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'q_proj' in name or 'k_proj' in name:
                param.mul_(sharpen)
    return model.to(dtype).eval()


def random_prompt(length: int, seed: int, vocab: int = 256):
    return torch.randint(0, vocab, (length, ), generator=torch.Generator().manual_seed(seed)).tolist()


def completion_logps(model, rows, prompt_lens, replay=None, temperature: float = 1.0, **inputs):
    """Log-probs of the completion tokens of each row under a full-sequence forward.

    Args:
        rows: Token lists (unpadded); the forward runs on `inputs['input_ids']` if given, else on one row.
        replay: A ReplayBatch, or None for the dense forward.
    """
    device = next(model.parameters()).device
    if 'input_ids' not in inputs:
        assert len(rows) == 1
        inputs['input_ids'] = torch.tensor(rows, device=device)
    starts = inputs.pop('starts', [0] * len(rows))
    batch_rows = inputs.pop('batch_rows', list(range(len(rows))))
    if replay is not None:
        replay.begin_forward()
        inputs['attention_mask'] = dummy_attention_mask(device)
        inputs[KV_EVICT_KEY] = replay
    logits = model(**inputs).logits.float() / temperature
    if replay is not None:
        replay.check_consumed()
    out = []
    for tokens, plen, start, brow in zip(rows, prompt_lens, starts, batch_rows):
        seg = logits[brow, start + plen - 1:start + len(tokens) - 1]
        target = torch.tensor(tokens[plen:], device=device)
        out.append(torch.log_softmax(seg, -1).gather(-1, target[:, None]).squeeze(-1))
    return out


def replay_for(results, device, **kwargs):
    """ReplayBatch for a batch holding exactly one row per generation result, unpadded (equal lengths)."""
    ids = torch.tensor([r.prompt_ids + r.token_ids for r in results])
    return build_replay_batch([r.record for r in results], ids, device=device, **kwargs)


class LoopCache:
    """Evicting cache of one sequence and one KV head, written as plain loops in float64.

    It follows the description of the keys_values algorithm step by step (including choosing the victims at
    the end of each call), and shares no code with the tensor implementation it is compared against.
    """

    def __init__(self, cfg: EvictionConfig, scale: float):
        self.cfg, self.scale = cfg, scale
        self.K = cfg.cache_length
        self.pos = [-1] * self.K  # token position per slot
        self.score = [0.0] * self.K
        self.vnorm = [0.0] * self.K
        self.fill = 0
        self.input_pos = 0
        self.next_positions = None
        self.use_initial_rule = False
        self.next_grace_pos = self.K - cfg.grace_period
        self.prefill_length = 0
        self.next_position = 0  # lastrec
        self.evict_at = {}

    def _write(self, slot, token_pos, vnorm, reset_score=True):
        old = self.pos[slot]
        if old >= 0 and old not in self.evict_at:
            self.evict_at[old] = self.chunk_start
        self.pos[slot] = token_pos
        self.vnorm[slot] = vnorm
        if reset_score:
            self.score[slot] = 0.0

    def call(self, q, k, v):
        """q: (G, n, D) query heads of this KV head; k, v: (n, D). Returns nothing; updates the state."""
        cfg, K, g = self.cfg, self.K, self.cfg.grace_period
        n = k.shape[0]
        self.chunk_start = self.input_pos
        vn = np.linalg.norm(v, axis=-1)
        first = self.input_pos == 0
        if first:
            for j in range(n):
                self._write(j, j, vn[j])
            self.fill = n
            self.prefill_length = n
            self.use_initial_rule = n == K
            self.next_position = n if n < K else cfg.init_grace_tokens
        elif not cfg.is_score_policy:
            start = cfg.init_grace_tokens
            for j in range(n):
                self._write(self.next_position, self.input_pos + j, vn[j])
                self.next_position += 1
                if self.next_position == K:
                    self.next_position = start
            self.fill = min(self.fill + n, K)
        elif self.fill < K:
            for j in range(n):
                self._write(self.fill + j, self.input_pos + j, vn[j])
            self.fill += n
        else:
            if self.use_initial_rule:
                keep = min(int(cfg.keep_initial_fraction * K), K - n)
                index = list(range(keep, keep + n))
                self.use_initial_rule = False
            else:
                index = self.next_positions[:n]
            if g == 0:
                for j in range(n):
                    self._write(index[j], self.input_pos + j, vn[j])
            else:
                prefix = K - g
                n2 = min(n, g)
                n1 = n - n2
                ring = [prefix + (self.next_grace_pos - prefix + j) % g for j in range(n2)]
                # move the oldest grace tokens to the victim slots, keeping their scores
                moved = [(self.pos[s], self.score[s], self.vnorm[s]) for s in ring]
                for j in range(n2):
                    self._write(index[j], moved[j][0], moved[j][2])
                    self.score[index[j]] = moved[j][1]
                for j in range(n1):
                    self._write(index[n2 + j], self.input_pos + j, vn[j])
                for j in range(n2):
                    # The moved token is not evicted: clear the slot before writing the new one.
                    self.pos[ring[j]] = -1
                    self._write(ring[j], self.input_pos + n1 + j, vn[n1 + j], reset_score=cfg.score_reset == 'reset')
                if n1 == 0:
                    self.next_grace_pos = (self.next_grace_pos - prefix + n) % g + prefix
        self.input_pos += n
        if first:
            self.keys = {j: k[j] for j in range(n)}
        else:
            for j in range(n):
                self.keys[self.input_pos - n + j] = k[j]
        # attention weights of this call over the occupied slots, in float64
        weights = np.zeros(K)
        if cfg.is_score_policy and not first:
            for i in range(n):
                qpos = self.input_pos - n + i
                vis = [s for s in range(K) if 0 <= self.pos[s] <= qpos]
                for head in range(q.shape[0]):
                    logits = np.array([q[head, i] @ self.keys[self.pos[s]] for s in vis]) * self.scale
                    p = np.exp(logits - logits.max())
                    p /= p.sum()
                    for s, w in zip(vis, p):
                        weights[s] += w / q.shape[0]
            if cfg.policy == 'h2o_vlen':
                weighted = np.array(self.vnorm) * weights
                weights = weighted / weighted.sum() * n
            for s in range(K):
                self.score[s] += weights[s]
        if cfg.is_score_policy and self.fill == K and not first:
            limit = K - g
            eff = []
            for s in range(limit):
                sc = self.score[s]
                if cfg.normalize_scores:
                    sc = sc / (self.input_pos - max(self.pos[s], self.prefill_length - 1))
                eff.append(sc)
            self.next_positions = sorted(range(limit), key=lambda s: (eff[s], s))
        # drop keys that are no longer cached
        live = set(p for p in self.pos if p >= 0)
        self.keys = {p: kk for p, kk in self.keys.items() if p in live}

    def survivors(self):
        return sorted(p for p in self.pos if p >= 0)
