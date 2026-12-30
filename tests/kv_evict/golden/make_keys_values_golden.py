"""Run in the keys_values environment. Drives keys_values KV cache classes with fixed random q/k/v streams
and stores, after every call: attention outputs, slot -> token position, and score buffers.

Usage: python make_keys_values_golden.py OUT_DIR
"""
import itertools
import sys
import torch
from keys_values.kvcache.base import KVCacheParams
from keys_values.kvcache.test_utils import create_kv_cache

out_dir = sys.argv[1]
torch.manual_seed(1234)


def schedule(K, first, chunks, singles):
    return [first] + list(chunks) + [1] * singles


CASES = []


def add(tag, name, K, n_head, n_groups, first, chunks, singles, batch=2, **kw):
    CASES.append(
        dict(
            tag=tag,
            name=name,
            K=K,
            n_head=n_head,
            n_groups=n_groups,
            batch=batch,
            sizes=schedule(K, first, chunks, singles),
            kwargs=kw))


K = 64
# lastrec: default pinned prefix, explicit prefix, no prefix; prefill shorter than the cache
add('lastrec_default', 'lastrec-default', K, 8, 2, K, [16, 16, 7], 150)
add('lastrec_grace4', 'lastrec-default', K, 8, 2, K, [16, 9], 120, init_grace_tokens=4)
add('lastrec_grace0', 'lastrec-default', K, 4, 4, K, [], 200, init_grace_tokens=0)
add('lastrec_shortprefill', 'lastrec-default', K, 8, 2, 40, [], 160)
# h2o: no grace
add('h2o_plain', 'h2o-default', K, 8, 2, K, [16, 16, 16, 5], 200)
add('h2o_keep0', 'h2o-default', K, 8, 2, K, [16, 16], 150, keep_initial_fraction=0.0)
add('h2o_keep25', 'h2o-default', K, 8, 4, K, [8, 8, 8], 150, keep_initial_fraction=0.25)
add('h2o_shortprefill', 'h2o-default', K, 8, 2, 40, [24, 16], 150)
add('h2o_shortprefill_singles', 'h2o-default', K, 8, 2, 50, [], 200)
add('h2o_decode_only', 'h2o-default', K, 4, 4, K, [], 250)
add('h2o_norm', 'h2o-default', K, 8, 2, K, [16, 16], 200, normalize_scores=True)
add('h2o_norm_short', 'h2o-default', K, 8, 2, 30, [34, 16], 150, normalize_scores=True)
# h2o with grace period (as shipped: no score reset in grace slots)
add('h2o_grace8', 'h2o-default', K, 8, 2, K, [16, 16, 4], 200, grace_period=8)
add('h2o_grace8_longchunk', 'h2o-default', K, 8, 2, K, [8, 20, 3, 8, 30], 150, grace_period=8)
add('h2o_grace8_short', 'h2o-default', K, 8, 2, 40, [16, 8], 200, grace_period=8)
add('h2o_grace4_singles', 'h2o-default', K, 4, 4, K, [], 300, grace_period=4)
add('h2o_grace8_norm', 'h2o-default', K, 8, 2, K, [16], 200, grace_period=8, normalize_scores=True)
add('h2o_grace16_b3', 'h2o-default', K, 8, 2, K, [12, 12], 200, batch=3, grace_period=16)
# h2o-vlen
add('vlen_plain', 'h2o-vlen-default', K, 8, 2, K, [16, 16], 200)
add('vlen_grace8', 'h2o-vlen-default', K, 8, 2, K, [16, 16, 30], 200, grace_period=8)
add('vlen_grace8_norm', 'h2o-vlen-default', K, 8, 2, 48, [16], 200, grace_period=8, normalize_scores=True)
# a larger cache and head size 128
add('h2o_big', 'h2o-default', 512, 16, 4, 512, [128, 128, 64], 300, batch=1, grace_period=32, head_size=128)

for case in CASES:
    kw = dict(case['kwargs'])
    head_size = kw.pop('head_size', 16)
    params = KVCacheParams(
        max_batch_size=case['batch'],
        n_query_groups=case['n_groups'],
        cache_length=case['K'],
        head_size=head_size,
        n_head=case['n_head'],
        dtype=torch.float32)
    cache = create_kv_cache(case['name'], params, **kw)
    N = sum(case['sizes'])
    B = case['batch']
    # Scale so that attention is selective and scores are well separated.
    q = torch.randn(B, case['n_head'], N, head_size) * 1.5
    k = torch.randn(B, case['n_groups'], N, head_size) * 1.5
    v = torch.randn(B, case['n_groups'], N, head_size) * (0.5 + torch.rand(B, case['n_groups'], N, 1) * 2)
    token_idx = torch.randint(0, 100, (B, N))
    calls = []
    pos = 0
    for num in case['sizes']:
        out = cache(
            query=q[:, :, pos:pos + num],
            key=k[:, :, pos:pos + num],
            value=v[:, :, pos:pos + num],
            token_idx=token_idx[:, pos:pos + num])
        pos += num
        tp = cache.token_positions().clone()  # (B, Hkv, current_length) or broadcast
        tp = tp.expand(B, case['n_groups'], tp.shape[-1]).clone()
        rec = dict(num=num, out=out.clone(), token_pos=tp)
        if hasattr(cache, 'scores'):
            rec['scores'] = cache.scores[:B, :, :tp.shape[-1]].clone()
        if hasattr(cache, 'v_norm'):
            rec['v_norm'] = cache.v_norm[:B, :, :tp.shape[-1]].clone()
        calls.append(rec)
    scale = cache.mha.get_scale_factor()
    torch.save(
        dict(
            case=case,
            q=q,
            k=k,
            v=v,
            calls=calls,
            scale=scale,
            head_size=head_size,
            max_forward_length=cache.max_forward_length(),
            init_grace_tokens=getattr(cache, 'init_grace_tokens', None)), f"{out_dir}/cache_{case['tag']}.pt")
    print(f"{case['tag']:28s} {case['name']:18s} N={N:4d} calls={len(calls):4d} scale={scale:.4f} "
          f"final_len={calls[-1]['token_pos'].shape[-1]}")
print('done', len(CASES))
