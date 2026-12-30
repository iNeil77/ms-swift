"""Cache mechanics and eviction policies of `swift.kv_evict`, with no model involved (checks A1-A4, A6).

`test_golden_*` compares against files written by the keys_values cache classes themselves; they are produced by
`make_keys_values_golden.py` in a keys_values environment and located through `KV_EVICT_GOLDEN_DIR`.
"""
import glob
import numpy as np
import os
import pytest
import torch

from swift.kv_evict import NEVER, EvictingLayer, EvictionConfig, attend, rollout_attention
from .common import LoopCache

GOLDEN_DIR = os.environ.get('KV_EVICT_GOLDEN_DIR')
GOLDEN_FILES = sorted(glob.glob(os.path.join(GOLDEN_DIR, 'cache_*.pt'))) if GOLDEN_DIR else []
KV_NAMES = {'lastrec-default': 'lastrec', 'h2o-default': 'h2o', 'h2o-vlen-default': 'h2o_vlen'}


def drive(layer, q, k, v, sizes, scale):
    """Feed the stream through the layer in chunks of `sizes`; returns the attention outputs."""
    pos, outs = 0, []
    for num in sizes:
        position_ids = (pos + torch.arange(num)).unsqueeze(0).expand(q.shape[0], -1)
        keys, values = layer.update(
            k[:, :, pos:pos + num], v[:, :, pos:pos + num], kwargs={'position_ids': position_ids})
        outs.append(rollout_attention(layer, q[:, :, pos:pos + num], keys, values, scale))
        pos += num
    return outs


def random_stream(batch, q_heads, kv_heads, length, dim, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, q_heads, length, dim, generator=g) * 1.5
    k = torch.randn(batch, kv_heads, length, dim, generator=g) * 1.5
    v = torch.randn(
        batch, kv_heads, length, dim, generator=g) * (0.5 + 2 * torch.rand(batch, kv_heads, length, 1, generator=g))
    return q.to(dtype), k.to(dtype), v.to(dtype)


@pytest.mark.skipif(not GOLDEN_FILES, reason='set KV_EVICT_GOLDEN_DIR to the keys_values golden files')
@pytest.mark.parametrize('path', GOLDEN_FILES, ids=[os.path.basename(p)[6:-3] for p in GOLDEN_FILES])
def test_golden_keys_values(path):
    """Same slot contents, scores and attention outputs as keys_values after every call (A1, A2, A3)."""
    gold = torch.load(path, weights_only=False)
    case = gold['case']
    kwargs = {k: v for k, v in case['kwargs'].items() if k != 'head_size'}
    cfg = EvictionConfig(policy=KV_NAMES[case['name']], cache_length=case['K'], **kwargs)
    layer = EvictingLayer(cfg, 0, gold['q'].shape[2])
    assert cfg.max_forward_length == gold['max_forward_length']
    pos = 0
    for index, call in enumerate(gold['calls']):
        num = call['num']
        q, k, v = (gold[name][:, :, pos:pos + num] for name in ('q', 'k', 'v'))
        position_ids = (pos + torch.arange(num)).unsqueeze(0).expand(q.shape[0], -1)
        keys, values = layer.update(k, v, kwargs={'position_ids': position_ids})
        out = rollout_attention(layer, q, keys, values, gold['scale'])
        pos += num
        fill = call['token_pos'].shape[-1]
        assert torch.equal(layer.slot_pos[:, :, :fill], call['token_pos'].long()), f'slots differ after call {index}'
        torch.testing.assert_close(out.reshape(out.shape[0], num, -1), call['out'], rtol=1e-4, atol=1e-5)
        if 'scores' in call:
            torch.testing.assert_close(layer.scores[:, :, :fill], call['scores'], rtol=1e-4, atol=1e-5)
        if 'v_norm' in call:
            torch.testing.assert_close(layer.v_norm[:, :, :fill], call['v_norm'], rtol=1e-5, atol=1e-6)


LOOP_CASES = [
    dict(policy='lastrec', cache_length=24),
    dict(policy='lastrec', cache_length=24, init_grace_tokens=0),
    dict(policy='h2o', cache_length=24),
    dict(policy='h2o', cache_length=24, keep_initial_fraction=0.0, normalize_scores=True),
    dict(policy='h2o', cache_length=24, grace_period=5, score_reset='as_shipped'),
    dict(policy='h2o', cache_length=24, grace_period=5, score_reset='reset'),
    dict(policy='h2o', cache_length=24, grace_period=5, score_reset='reset', normalize_scores=True),
    dict(policy='h2o_vlen', cache_length=24, grace_period=3, score_reset='reset'),
    dict(policy='h2o_vlen', cache_length=24, grace_period=3, score_reset='as_shipped'),
]
SCHEDULES = [
    [24, 8, 8, 3] + [1] * 60,  # full first chunk, chunks, then decode
    [24] + [1] * 80,  # decode right after a full prefill (initial rule on a single token)
    [10, 14, 7, 12] + [1] * 50,  # the cache fills on a chunk boundary after a short first chunk
    [17] + [1] * 70,  # the cache fills while decoding
    [24, 4, 9, 2, 6, 11] + [1] * 30,  # chunks longer and shorter than the grace period
]


@pytest.mark.parametrize('kwargs', LOOP_CASES, ids=lambda kw: '-'.join(f'{v}' for v in kw.values()))
@pytest.mark.parametrize('sizes', SCHEDULES, ids=lambda s: f'sched{len(s)}_{s[0]}')
def test_against_loop_reference(kwargs, sizes):
    """Survivors, scores and eviction times equal those of a float64 loop implementation (A3, reset mode
    included, which keys_values cannot serve as a reference for)."""
    cfg = EvictionConfig(**kwargs)
    if max(sizes[1:]) > cfg.max_forward_length:
        pytest.skip('chunk longer than the cache accepts')
    batch, q_heads, kv_heads, dim = 2, 4, 2, 8
    length = sum(sizes)
    q, k, v = random_stream(
        batch, q_heads, kv_heads, length, dim, seed=len(sizes) + cfg.cache_length, dtype=torch.float64)
    scale = dim**-0.5
    layer = EvictingLayer(cfg, 0, length)
    drive(layer, q, k, v, sizes, scale)
    groups = q_heads // kv_heads
    for b in range(batch):
        for h in range(kv_heads):
            ref = LoopCache(cfg, scale)
            pos = 0
            for num in sizes:
                ref.call(q[b, h * groups:(h + 1) * groups, pos:pos + num].numpy(), k[b, h, pos:pos + num].numpy(),
                         v[b, h, pos:pos + num].numpy())
                pos += num
            assert layer.survivors(b)[h].tolist() == ref.survivors()
            times = layer.evict_at[b, h, :length]
            expected = torch.full((length, ), NEVER, dtype=torch.int32)
            for token, when in ref.evict_at.items():
                expected[token] = when
            assert torch.equal(times, expected)
            if cfg.is_score_policy:
                mine = {int(p): float(s) for p, s in zip(layer.slot_pos[b, h], layer.scores[b, h]) if p >= 0}
                theirs = {p: s for p, s in zip(ref.pos, ref.score) if p >= 0}
                assert mine.keys() == theirs.keys()
                for token in mine:
                    # Score buffers are float32, whatever the model's dtype (as in keys_values).
                    assert mine[token] == pytest.approx(theirs[token], rel=1e-5, abs=1e-6)


@pytest.mark.parametrize('q_heads,kv_heads', [(1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (8, 1), (8, 2), (12, 4)])
@pytest.mark.parametrize('dim', [64, 128, 256])
@pytest.mark.parametrize('slots', [7, 100, 300])
def test_attend_against_float64(q_heads, kv_heads, dim, slots):
    """Attention output and per-slot weight sums over a partly empty buffer (A1, A2)."""
    g = torch.Generator().manual_seed(q_heads * 1000 + dim + slots)
    batch, num = 2, 5
    q = torch.randn(batch, q_heads, num, dim, generator=g)
    k = torch.randn(batch, kv_heads, slots, dim, generator=g)
    v = torch.randn(batch, kv_heads, slots, dim, generator=g)
    allowed = torch.rand(batch, kv_heads, num, slots, generator=g) > 0.3
    allowed[..., 0] = True  # every query sees something
    empty = slots // 3
    allowed[..., -empty:] = False if empty else allowed[..., -1:]
    scale = dim**-0.5
    out, weights = attend(q, k, v, allowed, scale, need_weights=True)
    groups = q_heads // kv_heads
    k64 = k.double().repeat_interleave(groups, dim=1)
    v64 = v.double().repeat_interleave(groups, dim=1)
    mask64 = allowed.repeat_interleave(groups, dim=1)
    logits = (q.double() @ k64.transpose(-1, -2)) * scale
    probs = torch.softmax(logits.masked_fill(~mask64, float('-inf')), dim=-1)
    torch.testing.assert_close(out.double(), probs @ v64, rtol=1e-4, atol=1e-5)
    ref_weights = probs.sum(2).reshape(batch, kv_heads, groups, slots).mean(2)
    torch.testing.assert_close(weights.double(), ref_weights, rtol=1e-4, atol=1e-6)
    # Each query spreads a total weight of one, so a KV head collects `num` in all.
    torch.testing.assert_close(weights.sum(-1), torch.full((batch, kv_heads), float(num)), rtol=1e-5, atol=1e-5)
    assert (weights >= 0).all()
    if empty:
        assert (weights[..., -empty:] == 0).all()


def test_half_precision_weights():
    """In bfloat16 the per-slot weights stay within 5e-4 of the float64 ones (A1)."""
    g = torch.Generator().manual_seed(5)
    q = torch.randn(1, 8, 1, 128, generator=g)
    k = torch.randn(1, 2, 200, 128, generator=g)
    v = torch.randn(1, 2, 200, 128, generator=g)
    scale = 128**-0.5
    _, w16 = attend(q.bfloat16(), k.bfloat16(), v.bfloat16(), None, scale, need_weights=True)
    _, w64 = attend(q.bfloat16().double(), k.bfloat16().double(), v.bfloat16().double(), None, scale, need_weights=True)
    assert (w16.double() - w64).abs().max() < 5e-4


@pytest.mark.parametrize(
    'kwargs',
    [dict(policy='h2o', grace_period=4),
     dict(policy='h2o_vlen'), dict(policy='lastrec')])
def test_deterministic_and_row_independent(kwargs):
    """A second run gives the same victims, and a row's decisions do not depend on its batch (A6)."""
    cfg = EvictionConfig(cache_length=32, **kwargs)
    sizes = [32, 8, 8] + [1] * 60
    q, k, v = random_stream(3, 4, 2, sum(sizes), 16, seed=11)
    first = EvictingLayer(cfg, 0, sum(sizes))
    drive(first, q, k, v, sizes, 0.25)
    second = EvictingLayer(cfg, 0, sum(sizes))
    drive(second, q, k, v, sizes, 0.25)
    assert torch.equal(first.slot_pos, second.slot_pos) and torch.equal(first.evict_at, second.evict_at)
    alone = EvictingLayer(cfg, 0, sum(sizes))
    drive(alone, q[1:2], k[1:2], v[1:2], sizes, 0.25)
    assert torch.equal(alone.evict_at[0], first.evict_at[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('kwargs', [dict(policy='h2o', grace_period=4), dict(policy='h2o_vlen')])
def test_cpu_gpu_same_decisions(kwargs):
    """CPU and GPU agree on every eviction for well separated scores (A6)."""
    cfg = EvictionConfig(cache_length=48, **kwargs)
    sizes = [48, 16] + [1] * 100
    q, k, v = random_stream(2, 4, 2, sum(sizes), 16, seed=3)
    cpu = EvictingLayer(cfg, 0, sum(sizes))
    drive(cpu, q, k, v, sizes, 0.25)
    gpu = EvictingLayer(cfg, 0, sum(sizes))
    drive(gpu, q.cuda(), k.cuda(), v.cuda(), sizes, 0.25)
    assert torch.equal(cpu.evict_at, gpu.evict_at.cpu())


def test_row_selection_and_batching():
    """Copying a prefilled row to a group, appending rows and dropping rows keep each row's state (A4)."""
    cfg = EvictionConfig(policy='h2o', cache_length=16, grace_period=2)
    q, k, v = random_stream(1, 4, 2, 60, 8, seed=7)
    whole = EvictingLayer(cfg, 0, 60)
    drive(whole, q.expand(3, -1, -1, -1), k.expand(3, -1, -1, -1), v.expand(3, -1, -1, -1), [16, 8] + [1] * 36, 0.35)
    shared = EvictingLayer(cfg, 0, 60)
    drive(shared, q[:, :, :24], k[:, :, :24], v[:, :, :24], [16, 8], 0.35)
    shared.select_rows(torch.zeros(2, dtype=torch.long))
    other = EvictingLayer(cfg, 0, 60)
    drive(other, q[:, :, :24], k[:, :, :24], v[:, :, :24], [16, 8], 0.35)
    shared.append_rows(other)
    pos = 24
    for step in range(36):
        if step == 20:
            shared.select_rows(torch.tensor([0, 2]))
        rows = shared.fill.shape[0]
        position_ids = torch.full((rows, 1), pos)
        keys, values = shared.update(
            k[:, :, pos:pos + 1].expand(rows, -1, -1, -1),
            v[:, :, pos:pos + 1].expand(rows, -1, -1, -1),
            kwargs={'position_ids': position_ids})
        rollout_attention(shared, q[:, :, pos:pos + 1].expand(rows, -1, -1, -1), keys, values, 0.35)
        pos += 1
    assert shared.fill.shape[0] == 2
    assert torch.equal(shared.evict_at, whole.evict_at[:2])
    torch.testing.assert_close(shared.scores, whole.scores[:2])


def test_block_eviction_fixes_victims_per_block():
    cfg = EvictionConfig(policy='h2o', cache_length=16, evict_every=4)
    q, k, v = random_stream(1, 2, 2, 56, 8, seed=9)
    layer = EvictingLayer(cfg, 0, 56)
    drive(layer, q, k, v, [16], 0.35)
    pos, ranked = 16, None
    for step in range(40):
        if step % 4 == 0:
            ranked = layer._rank_victims(4).clone()
        before = layer.slot_pos.clone()
        position_ids = torch.full((1, 1), pos)
        keys, values = layer.update(k[:, :, pos:pos + 1], v[:, :, pos:pos + 1], kwargs={'position_ids': position_ids})
        rollout_attention(layer, q[:, :, pos:pos + 1], keys, values, 0.35)
        if step >= 4:  # the first block still follows the initial rule
            changed = (before != layer.slot_pos).nonzero()[:, -1]
            assert torch.equal(changed, ranked[0, :, step % 4])
        pos += 1


def test_rejects_bad_calls():
    cfg = EvictionConfig(policy='h2o', cache_length=16, grace_period=4)
    q, k, v = random_stream(1, 2, 2, 64, 8, seed=1)
    layer = EvictingLayer(cfg, 0, 40)
    with pytest.raises(ValueError, match='position_ids'):
        layer.update(k[:, :, :4], v[:, :, :4], kwargs={})
    drive(layer, q, k, v, [10], 0.35)
    with pytest.raises(ValueError, match='continue the cached sequence'):
        layer.update(k[:, :, 10:11], v[:, :, 10:11], kwargs={'position_ids': torch.tensor([[12]])})
    with pytest.raises(ValueError, match='straddle'):
        layer.update(k[:, :, 10:20], v[:, :, 10:20], kwargs={'position_ids': torch.arange(10, 20)[None]})
    drive(EvictingLayer(cfg, 0, 40), q, k, v, [16], 0.35)
    full = EvictingLayer(cfg, 0, 40)
    drive(full, q, k, v, [16], 0.35)
    with pytest.raises(ValueError, match='exceeds what the cache accepts'):
        full.update(k[:, :, 16:29], v[:, :, 16:29], kwargs={'position_ids': torch.arange(16, 29)[None]})
    with pytest.raises(ValueError, match='eviction record holds'):
        drive(EvictingLayer(cfg, 0, 20), q, k, v, [16, 5], 0.35)


def test_config_validation_and_chunking():
    with pytest.raises(ValueError):
        EvictionConfig(policy='random')
    with pytest.raises(ValueError):
        EvictionConfig(policy='h2o', cache_length=16, grace_period=16)
    with pytest.raises(ValueError):
        EvictionConfig(policy='h2o', cache_length=16, score_reset='maybe')
    assert EvictionConfig(policy='lastrec', cache_length=4096).init_grace_tokens == 16
    assert EvictionConfig(policy='lastrec', cache_length=40).init_grace_tokens == 5
    cfg = EvictionConfig(policy='h2o', cache_length=100, grace_period=10, prefill_chunk_size=32)
    assert cfg.chunk_sizes(250) == [100, 32, 32, 32, 32, 22]
    assert cfg.chunk_sizes(60) == [60]
    # A continued sequence never straddles the point where the cache fills.
    assert cfg.chunk_sizes(70, done=60, fill=60) == [32, 8, 30]
    assert EvictionConfig(
        policy='h2o', cache_length=100, grace_period=90, prefill_chunk_size=32).chunk_sizes(130) == [100, 10, 10, 10]
