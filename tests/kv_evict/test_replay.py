"""Rollouts through the evicting cache and their replay in a full-sequence forward (checks B2, B3, B5, C1,
C3, C4, C5, C7-like layouts), on small random models in float32 / float64."""
import pytest
import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from swift.kv_evict import (KV_EVICT_KEY, NEVER, EvictingGenerator, EvictionConfig, EvictionRecordMismatch, ReplayBatch,
                            build_replay_batch, dummy_attention_mask, replay_attention)
from .common import completion_logps, random_prompt, replay_for, tiny_model

POLICIES = {
    'lastrec': dict(policy='lastrec', cache_length=40),
    'h2o': dict(policy='h2o', cache_length=40),
    'h2o-grace': dict(policy='h2o', cache_length=40, grace_period=5),
    'h2o-grace-reset': dict(policy='h2o', cache_length=40, grace_period=5, score_reset='reset'),
    'h2o-norm': dict(policy='h2o', cache_length=40, normalize_scores=True),
    'h2o-vlen': dict(policy='h2o_vlen', cache_length=40, grace_period=3),
    'h2o-block': dict(policy='h2o', cache_length=40, evict_every=4),
}


def generate(model, policy='h2o-grace', prompt_len=90, new_tokens=50, rows=2, seed=0, temperature=1.0, **overrides):
    cfg = EvictionConfig(**{**POLICIES[policy], 'prefill_chunk_size': 16, **overrides})
    gen = EvictingGenerator(model, cfg)
    g = torch.Generator(device=gen.device).manual_seed(seed)
    prompt = random_prompt(prompt_len, seed)
    return gen.generate([prompt] * rows, max_new_tokens=new_tokens, temperature=temperature, generator=g), gen


@pytest.mark.parametrize('family', ['qwen3', 'llama', 'granite'])
@pytest.mark.parametrize('policy', list(POLICIES))
def test_replay_reproduces_rollout(family, policy):
    """C1: at the rollout weights the replayed forward gives the sampling log-probs. C3: a dense forward does not."""
    model = tiny_model(family)
    results, _ = generate(model, policy)
    for result in results:
        tokens = result.prompt_ids + result.token_ids
        assert result.record.num_tokens == len(tokens) and result.record.num_evicted > 0
        rollout = torch.tensor(result.logprobs)
        replayed = completion_logps(model, [tokens], [90], replay_for([result], 'cpu', impl='dense'))[0]
        dense = completion_logps(model, [tokens], [90])[0]
        assert (replayed - rollout).abs().max() < 1e-5
        assert (dense - rollout).abs().mean() > 1e-3


@pytest.mark.parametrize('family', ['qwen3', 'granite'])
def test_no_eviction_equals_stock_model(family):
    """B2: with at least as many slots as tokens the engine is the stock model."""
    model = tiny_model(family)
    prompt = random_prompt(60, 3)
    gen = EvictingGenerator(model, EvictionConfig(policy='h2o', cache_length=256, prefill_chunk_size=16))
    result = gen.generate([prompt], max_new_tokens=40, temperature=0.0)[0]
    ids = torch.tensor([prompt])
    # An explicit mask: `generate` would otherwise treat prompt tokens equal to the pad id as padding.
    stock = model.generate(
        ids, attention_mask=torch.ones_like(ids), max_new_tokens=40, do_sample=False, pad_token_id=0, eos_token_id=None)
    assert result.token_ids == stock[0, 60:].tolist()
    dense = completion_logps(model, [prompt + result.token_ids], [60])[0]
    assert (dense - torch.tensor(result.logprobs)).abs().max() < 1e-5
    assert result.record.num_evicted == 0


def test_prefill_chunk_size_is_immaterial_without_eviction():
    """B3: reading the prompt in chunks of any size gives the same next-token logits when nothing is evicted."""
    model = tiny_model('qwen3')
    ids = torch.tensor([random_prompt(150, 5)])
    logits = []
    for chunk in (512, 64, 7, 1):
        gen = EvictingGenerator(model, EvictionConfig(policy='h2o', cache_length=512, prefill_chunk_size=chunk))
        logits.append(gen.read(gen.new_cache(200), ids))
    for other in logits[1:]:
        assert (other - logits[0]).abs().max() < 1e-4


@pytest.mark.parametrize('temperature', [0.6, 1.0])
def test_recorded_logprobs_are_tempered(temperature):
    """B5: the recorded log-prob is that of softmax(logits / temperature), the distribution sampled from."""
    model = tiny_model('qwen3')
    results, _ = generate(model, 'h2o', temperature=temperature)
    for result in results:
        tokens = result.prompt_ids + result.token_ids
        replayed = completion_logps(
            model, [tokens], [90], replay_for([result], 'cpu', impl='dense'), temperature=temperature)[0]
        assert (replayed - torch.tensor(result.logprobs)).abs().max() < 1e-5
    if temperature != 1.0:
        untempered = completion_logps(model, [tokens], [90], replay_for([result], 'cpu', impl='dense'))[0]
        assert (untempered - torch.tensor(result.logprobs)).abs().mean() > 1e-2


def _loss_and_grads(model, tokens, prompt_len, replay):
    model.zero_grad(set_to_none=True)
    logps = completion_logps(model, [tokens], [prompt_len], replay)[0]
    # A loss that weights tokens unevenly, as advantages do.
    weights = torch.linspace(0.5, 1.5, logps.numel(), dtype=logps.dtype)
    (-(logps * weights).sum()).backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return logps.detach(), grads


@pytest.mark.parametrize('policy', ['h2o-grace', 'lastrec', 'h2o-block'])
def test_implementations_agree(policy):
    """C4: dense, chunked and gather give the same log-probs and gradients, with and without gradient
    checkpointing of the layers and of the query chunks."""
    model = tiny_model('qwen3', dtype=torch.float64)
    result = generate(model, policy, prompt_len=120, new_tokens=40, rows=1)[0][0]
    tokens = result.prompt_ids + result.token_ids
    reference = _loss_and_grads(model, tokens, 120, replay_for([result], 'cpu', impl='dense'))
    variants = [
        dict(impl='chunked', chunk=32),
        dict(impl='chunked', chunk=1),
        dict(impl='gather', chunk=32),
        dict(impl='gather', chunk=7),
        dict(impl='gather', chunk=32, checkpoint_chunks=True),
        dict(impl='chunked', chunk=50, checkpoint_chunks=True),
        # The written-out kernel, which the rollout uses when it collects attention weights.
        dict(impl='dense', kernel='eager'),
        dict(impl='gather', chunk=32, kernel='eager'),
        dict(impl='gather', chunk=16, kernel='eager', block_bytes=1),  # one query per attention block
        dict(impl='chunked', chunk=50, kernel='eager', checkpoint_chunks=True),
    ]
    for variant in variants:
        logps, grads = _loss_and_grads(model, tokens, 120, replay_for([result], 'cpu', **variant))
        assert (logps - reference[0]).abs().max() < 1e-9, variant
        assert (grads - reference[1]).norm() / reference[1].norm() < 1e-8, variant
    # Layer-level gradient checkpointing: the layer is recomputed in the backward pass and must see the record.
    model.train()
    model.gradient_checkpointing_enable()
    try:
        for variant in (dict(impl='dense'), dict(impl='gather',
                                                 chunk=32), dict(impl='gather', chunk=32, checkpoint_chunks=True)):
            logps, grads = _loss_and_grads(model, tokens, 120, replay_for([result], 'cpu', **variant))
            assert (logps - reference[0]).abs().max() < 1e-9, variant
            assert (grads - reference[1]).norm() / reference[1].norm() < 1e-8, variant
    finally:
        model.gradient_checkpointing_disable()
        model.eval()


class _IncrementalLayer(CacheLayerMixin):
    """Keeps every token's key and value and, on each single-token call, returns those still in the cache at
    that step according to the eviction times. Gradients flow through the cached tensors."""

    def __init__(self, evict_at):
        super().__init__()
        self.evict_at = evict_at  # (H, T)
        self.keys_list, self.values_list = [], []

    def lazy_initialization(self, key_states, value_states):
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        assert key_states.shape[2] == 1
        self.keys_list.append(key_states)
        self.values_list.append(value_states)
        step = len(self.keys_list) - 1
        keys, values = torch.cat(self.keys_list, dim=2), torch.cat(self.values_list, dim=2)
        visible = self.evict_at[:, :step + 1] > step  # (H, step + 1)
        counts = visible.sum(-1)
        assert (counts == counts[0]).all()
        index = torch.stack([row.nonzero().squeeze(-1) for row in visible])[None, :, :, None]
        index = index.expand(-1, -1, -1, keys.shape[-1])
        return keys.gather(2, index), values.gather(2, index)

    def get_mask_sizes(self, query_length):
        return query_length, 0

    def get_seq_length(self):
        return len(self.keys_list)

    def get_max_length(self):
        return -1


@pytest.mark.parametrize('family', ['qwen3', 'llama', 'granite'])
@pytest.mark.parametrize('policy', ['h2o-grace', 'lastrec'])
def test_gradient_equals_incremental_recurrence(family, policy):
    """C5a: the gradient of the masked full-sequence forward equals that of decoding token by token through a
    bounded cache with the stock attention function, in float64."""
    model = tiny_model(family, dtype=torch.float64, layers=2)
    result = generate(
        model,
        policy,
        prompt_len=60,
        new_tokens=20,
        rows=1,
        cache_length=24,
        prefill_chunk_size=8,
        **({
            'grace_period': 3
        } if policy == 'h2o-grace' else {}))[0][0]
    tokens = result.prompt_ids + result.token_ids
    replayed, grads = _loss_and_grads(model, tokens, 60, replay_for([result], 'cpu', impl='dense'))

    times = result.record.evict_at.clone()
    cache = Cache(layers=[_IncrementalLayer(times[layer]) for layer in range(times.shape[0])])
    cache.get_seq_length = lambda layer_idx=0: cache.layers[layer_idx].get_seq_length()
    model.zero_grad(set_to_none=True)
    ids = torch.tensor([tokens])
    logits = []
    for step in range(len(tokens)):
        out = model(
            input_ids=ids[:, step:step + 1],
            position_ids=torch.tensor([[step]]),
            attention_mask=dummy_attention_mask('cpu'),  # one query, every returned key is visible
            cache=cache,
            use_cache=True)
        logits.append(out.logits[0, -1])
    logits = torch.stack(logits)
    logps = torch.log_softmax(logits[59:-1], -1).gather(-1, ids[0, 60:, None]).squeeze(-1)
    weights = torch.linspace(0.5, 1.5, logps.numel(), dtype=logps.dtype)
    (-(logps * weights).sum()).backward()
    incremental = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    # The RMSNorm of these models works in float32 whatever the model's dtype, which bounds the agreement of
    # two differently shaped computations at about 1e-7.
    assert (logps.detach() - replayed).abs().max() < 1e-5
    assert (incremental - grads).norm() / grads.norm() < 1e-6


def _mixed_results(model):
    """Generations with different prompt and completion lengths, each from its own rollout."""
    gen = EvictingGenerator(model, EvictionConfig(policy='h2o', cache_length=32, grace_period=4, prefill_chunk_size=8))
    g = torch.Generator().manual_seed(0)
    results = []
    for prompt_len, new in [(70, 30), (45, 12), (100, 21), (20, 40)]:
        results += gen.generate([random_prompt(prompt_len, prompt_len)], max_new_tokens=new, generator=g)
    return results


@pytest.mark.parametrize('layout', ['left', 'right', 'packed'])
@pytest.mark.parametrize('impl', ['dense', 'gather'])
def test_batch_layouts(layout, impl):
    """Padding on either side and packing into one row are folded into the eviction times: each sequence gets
    the log-probs of its own rollout, and no ordinary attention mask is involved."""
    model = tiny_model('qwen3')
    results = _mixed_results(model)
    rows = [r.prompt_ids + r.token_ids for r in results]
    prompt_lens = [len(r.prompt_ids) for r in results]
    width = max(map(len, rows))
    if layout == 'packed':
        ids = torch.tensor([sum(rows, [])])
        position_ids = torch.cat([torch.arange(len(r)) for r in rows])[None]
        starts = [sum(map(len, rows[:i])) for i in range(len(rows))]
        replay = build_replay_batch([r.record for r in results],
                                    ids,
                                    position_ids=position_ids,
                                    padding_free=True,
                                    impl=impl,
                                    chunk=16)
        logps = completion_logps(
            model,
            rows,
            prompt_lens,
            replay,
            input_ids=ids,
            position_ids=position_ids,
            starts=starts,
            batch_rows=[0] * len(rows))
    else:
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        position_ids = torch.zeros(len(rows), width, dtype=torch.long)
        starts = []
        for i, row in enumerate(rows):
            start = width - len(row) if layout == 'left' else 0
            starts.append(start)
            ids[i, start:start + len(row)] = torch.tensor(row)
            mask[i, start:start + len(row)] = 1
            position_ids[i, start:start + len(row)] = torch.arange(len(row))
        replay = build_replay_batch([r.record for r in results], ids, attention_mask=mask, impl=impl, chunk=16)
        logps = completion_logps(
            model, rows, prompt_lens, replay, input_ids=ids, position_ids=position_ids, starts=starts)
    for result, lp in zip(results, logps):
        assert (lp - torch.tensor(result.logprobs)).abs().max() < 1e-5


def test_shared_prefill_and_mixed_prompts():
    """Reading a shared prompt once gives every row the state it would have had alone, and rows with different
    prompts decode together."""
    model = tiny_model('qwen3')
    cfg = EvictionConfig(policy='h2o', cache_length=32, grace_period=4, prefill_chunk_size=8)
    gen = EvictingGenerator(model, cfg)
    a, b, c = random_prompt(80, 1), random_prompt(50, 2), random_prompt(20, 3)
    prompts = [a, a, b, a, c, b]
    shared = gen.generate(prompts, max_new_tokens=30, temperature=0.0, share_prompt_prefill=True)
    separate = gen.generate(prompts, max_new_tokens=30, temperature=0.0, share_prompt_prefill=False)
    alone = [gen.generate([p], max_new_tokens=30, temperature=0.0)[0] for p in prompts]
    for s, t, u in zip(shared, separate, alone):
        assert s.token_ids == t.token_ids == u.token_ids
        assert torch.equal(s.record.evict_at, t.record.evict_at) and torch.equal(s.record.evict_at, u.record.evict_at)
        assert max(abs(x - y) for x, y in zip(s.logprobs, u.logprobs)) < 1e-5


def test_rows_stop_independently():
    model = tiny_model('qwen3')
    gen = EvictingGenerator(model, EvictionConfig(policy='h2o', cache_length=32, prefill_chunk_size=8))
    prompt = random_prompt(60, 4)
    free = gen.generate([prompt] * 4, max_new_tokens=40, generator=torch.Generator().manual_seed(2))
    # Stop two of the rows early through their own tokens and check the others are unchanged.
    stop_tokens = {free[0].token_ids[10], free[2].token_ids[25]}
    stopped = gen.generate(
        [prompt] * 4, max_new_tokens=40, generator=torch.Generator().manual_seed(2), eos_token_ids=stop_tokens)
    for result in stopped:
        assert result.finish_reason == ('stop' if result.token_ids[-1] in stop_tokens else 'length')
        assert not (set(result.token_ids[:-1]) & stop_tokens)
        replayed = completion_logps(model, [result.prompt_ids + result.token_ids], [60],
                                    replay_for([result], 'cpu', impl='dense'))[0]
        assert (replayed - torch.tensor(result.logprobs)).abs().max() < 1e-5
    assert any(r.finish_reason == 'stop' for r in stopped)


def test_chunked_reread_record():
    """The record of a chunked re-read (keys_values' gradient pass) is self-consistent, and differs from the
    rollout's over the completion, where the rollout evicts after every token."""
    model = tiny_model('qwen3')
    result, gen = generate(model, 'h2o-grace', rows=1)
    result = result[0]
    tokens = result.prompt_ids + result.token_ids
    logps, record = gen.reread(tokens, 90)
    assert record.source == 'trainer_chunked' and record.num_tokens == len(tokens)
    replay = build_replay_batch([record], torch.tensor([tokens]), impl='dense')
    replayed = completion_logps(model, [tokens], [90], replay)[0]
    assert (replayed - torch.tensor(logps)).abs().max() < 1e-5
    # Both read the prompt in the same chunks; they part ways inside the completion.
    same = (record.evict_at == result.record.evict_at)
    assert not same.all()
    assert (torch.tensor(logps) - torch.tensor(result.logprobs)).abs().mean() > 1e-4


def test_record_must_match_tokens():
    model = tiny_model('qwen3')
    result = generate(model, rows=1)[0][0]
    tokens = result.prompt_ids + result.token_ids
    ids = torch.tensor([tokens])
    with pytest.raises(EvictionRecordMismatch, match='no eviction record'):
        build_replay_batch([None], ids)
    changed = list(tokens)
    changed[5] = (changed[5] + 1) % 256
    with pytest.raises(EvictionRecordMismatch, match='not the tokens the engine'):
        build_replay_batch([result.record], torch.tensor([changed]))
    with pytest.raises(EvictionRecordMismatch, match='encoded only'):
        build_replay_batch([result.record], ids[:, :-3])
    # Tokens appended by the trainer after the rollout's last token are accepted and stay visible.
    extended = torch.tensor([tokens + [1, 2]])
    replay = build_replay_batch([result.record], extended)
    assert (replay.evict_at[0, :, :, -2:] == extended.shape[1]).all()


def test_layer_that_ignores_the_record_is_reported():
    """A model whose attention does not go through the registry would run dense; the check must raise."""
    model = tiny_model('qwen3')
    result = generate(model, rows=1)[0][0]
    tokens = result.prompt_ids + result.token_ids
    model.config._attn_implementation = 'eager'
    try:
        with pytest.raises(RuntimeError, match='did not apply the eviction record'):
            completion_logps(model, [tokens], [90], replay_for([result], 'cpu'))
    finally:
        model.config._attn_implementation = 'sdpa'
    # Without the keyword the wrapped function is the stock one.
    dense = completion_logps(model, [tokens], [90])[0]
    assert (dense - torch.tensor(result.logprobs)).abs().mean() > 1e-3


def test_head_subset_and_padding_as_under_ulysses():
    """After the Ulysses all-to-all a rank holds the full sequence for a slice of the heads, padded to a
    multiple of the world size: the replayed attention of the slice equals the slice of the full result."""
    g = torch.Generator().manual_seed(0)
    batch, q_heads, kv_heads, length, dim = 2, 8, 4, 37, 16
    q = torch.randn(batch, q_heads, length + 3, dim, generator=g)
    k = torch.randn(batch, kv_heads, length + 3, dim, generator=g)
    v = torch.randn(batch, kv_heads, length + 3, dim, generator=g)
    span = torch.randint(1, 20, (batch, 1, kv_heads, length), generator=g)
    evict_at = (torch.arange(length) + span).clamp(max=length).to(torch.int32)
    replay = ReplayBatch(evict_at, impl='gather', chunk=8)
    full = replay_attention(q, k, v, replay.layer(0, kv_heads), dim**-0.5, impl='dense')
    for world in (2, 4):
        local_kv, local_q = kv_heads // world, q_heads // world
        for rank in range(world):
            replay.head_offset_fn = lambda local, rank=rank: rank * local
            part = replay_attention(
                q[:, rank * local_q:(rank + 1) * local_q],
                k[:, rank * local_kv:(rank + 1) * local_kv],
                v[:, rank * local_kv:(rank + 1) * local_kv],
                replay.layer(0, local_kv),
                dim**-0.5,
                impl='gather',
                chunk=8)
            torch.testing.assert_close(part, full[:, :, rank * local_q:(rank + 1) * local_q], rtol=1e-5, atol=1e-6)
    # Padding positions past the record see only themselves, so they cannot change real positions.
    longer = replay_attention(
        torch.cat([q, q[:, :, :5]], 2),
        torch.cat([k, k[:, :, :5]], 2),
        torch.cat([v, v[:, :, :5]], 2),
        evict_at[:, 0],
        dim**-0.5,
        impl='chunked',
        chunk=8)
    torch.testing.assert_close(longer[:, :length], full[:, :length], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the SDPA backends are a GPU matter')
def test_masked_attention_does_not_depend_on_the_process_backend_setting():
    """vLLM switches the cuDNN backend of `scaled_dot_product_attention` off at import. The masked attention
    gives the same output and gradient either way, and leaves the process setting as it found it."""
    from swift.kv_evict import attend_sdpa
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 8, 64, 32, generator=g).cuda().requires_grad_()
    k = torch.randn(1, 2, 300, 32, generator=g).cuda().requires_grad_()
    v = torch.randn(1, 2, 300, 32, generator=g).cuda().requires_grad_()
    allowed = (torch.rand(1, 2, 64, 300, generator=g) > 0.2).cuda()
    allowed[..., 0] = True
    results = []
    before = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        for enabled in (True, False):
            torch.backends.cuda.enable_cudnn_sdp(enabled)
            for repeats in (True, False):  # with a cuDNN plan for the shape, and on the other backends
                out = attend_sdpa(q, k, v, allowed, 32**-0.5, repeats=repeats)
                grads = torch.autograd.grad(out.square().sum(), (q, k, v))
                assert torch.backends.cuda.cudnn_sdp_enabled() == enabled
                results.append((out.detach(), grads))
    finally:
        torch.backends.cuda.enable_cudnn_sdp(before)
    for out, grads in results[1:]:
        torch.testing.assert_close(out, results[0][0], rtol=1e-4, atol=1e-5)
        for a, b in zip(grads, results[0][1]):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
            assert torch.isfinite(a).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the SDPA backends are a GPU matter')
def test_cudnn_plans_are_bounded():
    """cuDNN keeps a plan, and host memory, for every shape it has seen. Only shapes that repeat are given to
    it, and no more than a fixed number of them."""
    import swift.kv_evict.attention as attention
    saved = set(attention._CUDNN_SHAPES)
    try:
        attention._CUDNN_SHAPES.clear()
        g = torch.Generator().manual_seed(0)
        for num in range(8, 8 + attention.CUDNN_SHAPE_LIMIT + 20):
            q = torch.randn(1, 4, num, 16, generator=g).cuda()
            k = torch.randn(1, 2, num + 5, 16, generator=g).cuda()
            allowed = torch.ones(1, 1, num, num + 5, dtype=torch.bool).cuda()
            attention.attend_sdpa(q, k, k, allowed, 0.25)  # a shape that occurs once
            assert not attention._CUDNN_SHAPES
        for num in range(8, 8 + attention.CUDNN_SHAPE_LIMIT + 20):
            q = torch.randn(1, 4, num, 16, generator=g).cuda()
            k = torch.randn(1, 2, num + 5, 16, generator=g).cuda()
            allowed = torch.ones(1, 1, num, num + 5, dtype=torch.bool).cuda()
            attention.attend_sdpa(q, k, k, allowed, 0.25, repeats=True)
        assert len(attention._CUDNN_SHAPES) == attention.CUDNN_SHAPE_LIMIT
    finally:
        attention._CUDNN_SHAPES.clear()
        attention._CUDNN_SHAPES.update(saved)
