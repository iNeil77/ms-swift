"""Supervised training through the evicting cache (`ChunkedEviction`): the attention layers take the eviction
decisions inside the full-sequence forward. Checked against the engine's chunk-by-chunk forward, against the
incremental bounded-cache recurrence, and for independence of batch layout."""
import pytest
import torch
from transformers.cache_utils import Cache

from swift.kv_evict import (KV_EVICT_KEY, NEVER, ChunkedEviction, EvictingGenerator, EvictingLayer, EvictionConfig,
                            chunked_record, dummy_attention_mask, sequence_spans, slot_weights, slot_weights_sdpa)
from .common import random_prompt, tiny_model
from .test_replay import _IncrementalLayer

CONFIGS = {
    'lastrec': dict(policy='lastrec', cache_length=40),
    'h2o': dict(policy='h2o', cache_length=40),
    'h2o-grace': dict(policy='h2o', cache_length=40, grace_period=5),
    'h2o-grace-reset': dict(policy='h2o', cache_length=40, grace_period=5, score_reset='reset'),
    'h2o-vlen-norm': dict(policy='h2o_vlen', cache_length=40, grace_period=3, normalize_scores=True),
}


def sft_forward(model, ids, state, **inputs):
    state.begin_forward()
    out = model(input_ids=ids, attention_mask=dummy_attention_mask(ids.device), **{KV_EVICT_KEY: state}, **inputs)
    state.check_consumed(model.config.num_hidden_layers)
    return out


def records_of(state, model):
    return torch.stack([state.records[layer] for layer in range(model.config.num_hidden_layers)], dim=1)


def engine_read(model, cfg, tokens, skip_last_token=True):
    """Logits and eviction times of the engine reading `tokens` chunk by chunk (what keys_values trains through).
    keys_values feeds a sequence without its final token, which is a target only."""
    gen = EvictingGenerator(model, cfg)
    cache = gen.new_cache(len(tokens))
    read = len(tokens) - 1 if skip_last_token else len(tokens)
    with torch.no_grad():
        logits = gen.read(cache, torch.tensor([tokens[:read]]), all_logits=True)[0]
    times = cache.eviction_record(0, read).long()
    return logits, torch.where(times == NEVER, torch.full_like(times, len(tokens)), times)


@pytest.mark.parametrize('family', ['qwen3', 'llama', 'granite'])
@pytest.mark.parametrize('name', list(CONFIGS))
@pytest.mark.parametrize('score_kernel', ['eager', 'sdpa'])
def test_forward_equals_chunked_read(family, name, score_kernel):
    """Same eviction decisions and logits as reading the sequence chunk by chunk through the cache."""
    model = tiny_model(family, dtype=torch.float64)
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS[name])
    tokens = random_prompt(173, 7)
    ref_logits, ref_times = engine_read(model, cfg, tokens)
    state = ChunkedEviction(cfg, [(0, 0, len(tokens))], chunk=16, score_kernel=score_kernel)
    with torch.no_grad():
        logits = sft_forward(model, torch.tensor([tokens]), state).logits[0]
    records = records_of(state, model)[0].long()
    assert torch.equal(records[..., :-1], ref_times)
    assert (records[..., -1] == len(tokens)).all()
    assert (logits[:-1] - ref_logits).abs().max() < 1e-5
    assert (ref_times < len(tokens)).float().mean() > 0.5


@pytest.mark.parametrize('name', ['lastrec', 'h2o-grace'])
@pytest.mark.parametrize('length', [89, 90, 104, 105])
def test_final_token_is_not_read(name, length):
    """The chunk schedule is that of the sequence without its final token. With K = 40 and chunks of 16, a
    sequence of 89 tokens is read as [40, 16, 16, 16]; reading the final token too would add a chunk and an
    eviction that the positions carrying loss never see in keys_values."""
    model = tiny_model('qwen3', dtype=torch.float64)
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS[name])
    tokens = random_prompt(length, 11)
    ref_logits, ref_times = engine_read(model, cfg, tokens)
    assert cfg.chunk_sizes(length - 1) == [40] + [16] * ((length - 41) // 16) + [(length - 41) % 16] * bool(
        (length - 41) % 16)
    state = ChunkedEviction(cfg, [(0, 0, length)], chunk=16)
    with torch.no_grad():
        logits = sft_forward(model, torch.tensor([tokens]), state).logits[0]
    assert torch.equal(records_of(state, model)[0].long()[..., :-1], ref_times)
    assert (logits[:-1] - ref_logits).abs().max() < 1e-5
    # Reading all tokens evicts one more token before the last chunk.
    full = ChunkedEviction(cfg, [(0, 0, length)], chunk=16, skip_last_token=False)
    with torch.no_grad():
        sft_forward(model, torch.tensor([tokens]), full)
    evicted = (records_of(state, model) < length).sum(-1)
    assert ((records_of(full, model) < length).sum(-1) == evicted + 1).all()
    all_logits, all_times = engine_read(model, cfg, tokens, skip_last_token=False)
    assert torch.equal(records_of(full, model)[0].long(), all_times)


def _sft_grads(model, ids, labels, state):
    model.zero_grad(set_to_none=True)
    loss = sft_forward(model, ids, state, labels=labels).loss
    loss.backward()
    return loss.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.mark.parametrize('family', ['qwen3', 'granite'])
@pytest.mark.parametrize('name', ['lastrec', 'h2o-grace'])
def test_gradient_equals_incremental_recurrence(family, name):
    """The gradient of the loss equals that of feeding the tokens one by one through a bounded cache that
    drops each token when it is evicted, with the stock attention function."""
    model = tiny_model(family, dtype=torch.float64, layers=2)
    cfg = EvictionConfig(prefill_chunk_size=8, **{**CONFIGS[name], 'cache_length': 24})
    tokens = random_prompt(90, 3)
    ids = torch.tensor([tokens])
    labels = ids.clone()
    labels[:, :50] = -100
    state = ChunkedEviction(cfg, [(0, 0, len(tokens))], chunk=8)
    loss, grads = _sft_grads(model, ids, labels, state)

    times = records_of(state, model)[0]
    cache = Cache(layers=[_IncrementalLayer(times[layer]) for layer in range(times.shape[0])])
    cache.get_seq_length = lambda layer_idx=0: cache.layers[layer_idx].get_seq_length()
    model.zero_grad(set_to_none=True)
    logits = []
    for step in range(len(tokens)):
        out = model(
            input_ids=ids[:, step:step + 1],
            position_ids=torch.tensor([[step]]),
            attention_mask=dummy_attention_mask('cpu'),
            cache=cache,
            use_cache=True)
        logits.append(out.logits[0, -1])
    logits = torch.stack(logits)
    ref_loss = torch.nn.functional.cross_entropy(logits[:-1], labels[0, 1:], ignore_index=-100)
    ref_loss.backward()
    ref_grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert abs(loss - ref_loss) < 1e-6
    assert (grads - ref_grads).norm() / ref_grads.norm() < 1e-6


@pytest.mark.parametrize('use_reentrant', [False, True])
@pytest.mark.parametrize('score_kernel', ['eager', 'sdpa'])
def test_gradient_checkpointing_reuses_the_decisions(use_reentrant, score_kernel, monkeypatch):
    """A checkpointed layer is run again for the backward pass. It must use the decisions of its forward pass
    and not take them again, and the gradient must not change."""
    model = tiny_model('qwen3', dtype=torch.float64)
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS['h2o-grace'])
    ids = torch.tensor([random_prompt(150, 5)])
    labels = ids.clone()
    labels[:, :100] = -100
    _, reference = _sft_grads(model, ids, labels,
                              ChunkedEviction(cfg, [(0, 0, 150)], chunk=16, score_kernel=score_kernel))

    import swift.kv_evict.attention as attention
    calls = []
    original = attention.chunked_record
    monkeypatch.setattr(attention, 'chunked_record', lambda *a, **k: calls.append(1) or original(*a, **k))
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': use_reentrant})
    try:
        state = ChunkedEviction(cfg, [(0, 0, 150)], chunk=16, score_kernel=score_kernel)
        _, grads = _sft_grads(model, ids, labels, state)
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
    assert len(calls) == model.config.num_hidden_layers
    assert (grads - reference).norm() / reference.norm() < 1e-8


@pytest.mark.parametrize('layout', ['right', 'left', 'packed'])
def test_decisions_do_not_depend_on_the_batch(layout):
    """Every sequence is read with its own chunks: its eviction times and logits are those it has alone,
    whatever it is padded or packed with."""
    model = tiny_model('qwen3', dtype=torch.float64)
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS['h2o-grace'])
    rows = [random_prompt(n, n) for n in (130, 77, 201, 130)]
    alone = [engine_read(model, cfg, row) for row in rows]
    width = max(map(len, rows))
    if layout == 'packed':
        ids = torch.tensor([sum(rows, [])])
        position_ids = torch.cat([torch.arange(len(r)) for r in rows])[None]
        spans = sequence_spans(ids, None, position_ids, padding_free=True)
        extra = {'position_ids': position_ids}
    else:
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        position_ids = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            start = width - len(row) if layout == 'left' else 0
            ids[i, start:start + len(row)] = torch.tensor(row)
            mask[i, start:start + len(row)] = 1
            position_ids[i, start:start + len(row)] = torch.arange(len(row))
        spans = sequence_spans(ids, mask)
        extra = {'position_ids': position_ids}
    state = ChunkedEviction(cfg, spans, chunk=16)
    with torch.no_grad():
        logits = sft_forward(model, ids, state, **extra).logits
    records = records_of(state, model)
    for (row, start, end), (ref_logits, ref_times) in zip(spans, alone):
        assert torch.equal(records[row, :, :, start:end - 1].long() - start, ref_times)
        assert (records[row, :, :, end - 1] == end).all()
        assert (logits[row, start:end - 1] - ref_logits).abs().max() < 1e-5


@pytest.mark.parametrize('layout', ['right', 'packed'])
@pytest.mark.parametrize('name', ['lastrec', 'h2o-grace'])
def test_batch_gradient_is_the_sum_over_sequences(layout, name):
    """Padded or packed with others, a sequence contributes the gradient it has alone."""
    model = tiny_model('qwen3', dtype=torch.float64, layers=2)
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS[name])
    rows = [random_prompt(n, n) for n in (97, 150, 61)]

    def summed_loss(ids, state, targets, **extra):
        logits = sft_forward(model, ids, state, **extra).logits
        return sum(
            torch.nn.functional.cross_entropy(logits[row, start + 30:end - 1], target, reduction='sum')
            for (row, start, end), target in zip(state.spans, targets))

    targets = [torch.tensor(row[31:]) for row in rows]
    reference = None
    for row, target in zip(rows, targets):
        model.zero_grad(set_to_none=True)
        summed_loss(torch.tensor([row]), ChunkedEviction(cfg, [(0, 0, len(row))], chunk=16), [target]).backward()
        grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        reference = grads if reference is None else reference + grads
    if layout == 'packed':
        ids = torch.tensor([sum(rows, [])])
        position_ids = torch.cat([torch.arange(len(r)) for r in rows])[None]
        spans = sequence_spans(ids, None, position_ids, padding_free=True)
    else:
        width = max(map(len, rows))
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        position_ids = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
            mask[i, :len(row)] = 1
            position_ids[i, :len(row)] = torch.arange(len(row))
        spans = sequence_spans(ids, mask)
    model.zero_grad(set_to_none=True)
    summed_loss(ids, ChunkedEviction(cfg, spans, chunk=16), targets, position_ids=position_ids).backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert (grads - reference).norm() / reference.norm() < 1e-9


@pytest.mark.parametrize('layout', ['right', 'left', 'packed'])
def test_sequences_that_fit_the_cache_are_dense(layout):
    """Sequences no longer than the cache evict nothing: packed or padded with longer ones, their logits are
    those of the dense model, and the longer ones keep the logits they have alone. The short ones are attended
    to in groups of similar length."""
    model = tiny_model('qwen3', dtype=torch.float64)
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS['h2o-grace'])
    rows = [random_prompt(n, n) for n in (12, 130, 37, 40, 25, 77, 41, 9, 38)]
    with torch.no_grad():
        dense = [model(input_ids=torch.tensor([row])).logits[0] for row in rows]
    alone = [engine_read(model, cfg, row) for row in rows]
    width = max(map(len, rows))
    if layout == 'packed':
        ids = torch.tensor([sum(rows, [])])
        position_ids = torch.cat([torch.arange(len(r)) for r in rows])[None]
        spans = sequence_spans(ids, None, position_ids, padding_free=True)
    else:
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        position_ids = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            start = width - len(row) if layout == 'left' else 0
            ids[i, start:start + len(row)] = torch.tensor(row)
            mask[i, start:start + len(row)] = 1
            position_ids[i, start:start + len(row)] = torch.arange(len(row))
        spans = sequence_spans(ids, mask)
    state = ChunkedEviction(cfg, spans, chunk=16)
    assert sum(state.fits_cache(start, end) for _, start, end in spans) == 7
    with torch.no_grad():
        logits = sft_forward(model, ids, state, position_ids=position_ids).logits
    records = records_of(state, model)
    for (row, start, end), tokens, dense_logits, (ref_logits, _) in zip(spans, rows, dense, alone):
        if len(tokens) - 1 <= cfg.cache_length:
            assert (logits[row, start:end] - dense_logits).abs().max() < 1e-6
            assert (records[row, :, :, start:end] == end).all()
        else:
            assert (logits[row, start:end - 1] - ref_logits).abs().max() < 1e-5


def test_head_subset_as_under_ulysses():
    """A rank that holds a slice of the heads takes the decisions of exactly those heads."""
    g = torch.Generator().manual_seed(0)
    batch, q_heads, kv_heads, length, dim = 2, 8, 4, 150, 16
    q = torch.randn(batch, q_heads, length + 2, dim, generator=g) * 1.5
    k = torch.randn(batch, kv_heads, length + 2, dim, generator=g) * 1.5
    v = torch.randn(batch, kv_heads, length + 2, dim, generator=g)
    cfg = EvictionConfig(policy='h2o', cache_length=40, grace_period=4, prefill_chunk_size=16)
    spans = [(0, 0, length), (1, 0, length)]
    full = chunked_record(q, k, v, cfg, dim**-0.5, spans)
    # The two trailing positions stand for the padding sequence parallelism adds: visible to themselves only.
    assert torch.equal(full[:, :, length:], torch.tensor([length + 1, length + 2]).expand(batch, kv_heads, 2))
    for world in (2, 4):
        local_q, local_kv = q_heads // world, kv_heads // world
        for rank in range(world):
            part = chunked_record(q[:, rank * local_q:(rank + 1) * local_q], k[:,
                                                                               rank * local_kv:(rank + 1) * local_kv],
                                  v[:, rank * local_kv:(rank + 1) * local_kv], cfg, dim**-0.5, spans)
            assert torch.equal(part, full[:, rank * local_kv:(rank + 1) * local_kv])


def test_score_kernels_agree():
    g = torch.Generator().manual_seed(1)
    q = torch.randn(2, 8, 30, 16, generator=g)
    k = torch.randn(2, 2, 90, 16, generator=g)
    allowed = torch.rand(2, 2, 30, 90, generator=g) > 0.2
    allowed[..., 0] = True
    eager = slot_weights(q, k, allowed, 0.25)
    torch.testing.assert_close(slot_weights_sdpa(q, k, allowed, 0.25), eager, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(slot_weights(q, k, allowed, 0.25, block_bytes=1), eager, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(eager.sum(-1), torch.full((2, 2), 30.0), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32, torch.bfloat16])
def test_chunk_score_kernel_equals_the_general_one(dtype):
    """The kernel that masks only the chunk's own columns gives the weights of the general masked kernel."""
    from swift.kv_evict import chunk_slot_weights
    g = torch.Generator().manual_seed(2)
    batch, q_heads, kv_heads, slots, num, dim, first = 2, 8, 2, 90, 30, 16, 500
    q = torch.randn(batch, q_heads, num, dim, generator=g).to(dtype)
    k = torch.randn(batch, kv_heads, slots, dim, generator=g).to(dtype)
    # Each row and head keeps the chunk's tokens in different slots; the other slots hold earlier tokens.
    slot_pos = torch.empty(batch, kv_heads, slots, dtype=torch.long)
    for b in range(batch):
        for h in range(kv_heads):
            perm = torch.randperm(slots, generator=g)
            slot_pos[b, h, perm[:num]] = first + torch.arange(num)
            slot_pos[b, h, perm[num:]] = torch.randperm(first, generator=g)[:slots - num]
    query_pos = first + torch.arange(num)
    allowed = slot_pos.unsqueeze(2) <= query_pos[None, None, :, None]
    general = slot_weights(q, k, allowed, 0.25)
    tolerance = dict(rtol=1e-9, atol=1e-12) if dtype == torch.float64 else dict(rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(chunk_slot_weights(q, k, slot_pos, first, 0.25), general, **tolerance)
    # Blocks of queries are added up in float32, the precision of the scores.
    torch.testing.assert_close(
        chunk_slot_weights(q, k, slot_pos, first, 0.25, block_bytes=1), general, rtol=2e-5, atol=1e-6)
    if torch.cuda.is_available():
        on_gpu = chunk_slot_weights(q.cuda(), k.cuda(), slot_pos.cuda(), first, 0.25).cpu()
        torch.testing.assert_close(on_gpu, general, rtol=2e-5, atol=1e-6)


def test_chunk_boundaries_follow_the_read():
    cfg = EvictionConfig(policy='h2o', cache_length=100, prefill_chunk_size=32)
    state = ChunkedEviction(cfg, [(0, 0, 250)], chunk=32)
    # The cache-sized first chunk is cut into attention chunks; later chunks start where evictions happen.
    assert state.boundaries(250) == [0, 32, 64, 96, 100, 132, 164, 196, 228]
    assert state.boundaries(256)[-1] == 250
    assert ChunkedEviction(cfg, [(0, 0, 100), (1, 0, 250)], chunk=32).boundaries(250) is None
    # The final token is not read: it opens no chunk of its own and attends with the last one.
    assert ChunkedEviction(cfg, [(0, 0, 229)], chunk=32).boundaries(229) == [0, 32, 64, 96, 100, 132, 164, 196]
    assert ChunkedEviction(
        cfg, [(0, 0, 229)], chunk=32,
        skip_last_token=False).boundaries(229) == [0, 32, 64, 96, 100, 132, 164, 196, 228]
    # In a batch of several sequences each one is attended to in its own chunks.
    assert ChunkedEviction(
        cfg, [(0, 0, 100), (1, 0, 250)], chunk=32).span_boundaries(229) == [0, 32, 64, 96, 100, 132, 164, 196]
    assert ChunkedEviction(cfg, [(0, 0, 100), (1, 0, 250)], chunk=32).span_boundaries(60) == [0, 32]


def test_unsorted_lowest_order():
    """keys_values' `max_chunk_size` path takes the first entries of `topk(sorted=False)`: on CUDA, the slots
    below the k-th lowest score in slot order, then slots tied with it."""
    from swift.kv_evict.cache import unsorted_lowest
    scores = torch.tensor([[[5.0, 1.0, 4.0, 2.0, 3.0, 0.0]]])
    assert unsorted_lowest(scores, 4).tolist() == [[[1, 3, 5, 4]]]
    tied = torch.tensor([[[2.0, 0.0, 2.0, 1.0, 2.0, 0.0, 3.0]]])
    assert unsorted_lowest(tied, 4).tolist() == [[[1, 3, 5, 0]]]
    assert unsorted_lowest(tied, 5).tolist() == [[[1, 3, 5, 0, 2]]]
    if torch.cuda.is_available():
        g = torch.Generator().manual_seed(0)
        for shape, k in (((1, 8, 480), 128), ((2, 8, 16384), 1024), ((4, 8, 40000), 1024), ((1, 2, 3000), 7)):
            for ties in (False, True):
                values = torch.rand(shape, generator=g)
                if ties:
                    values = (values * 50).floor()
                values = values.cuda()
                expected = values.topk(k, dim=-1, largest=False, sorted=False)[1]
                assert torch.equal(unsorted_lowest(values, k), expected)


@pytest.mark.parametrize('grace', [0, 5])
def test_max_chunk_size_changes_only_short_chunks(grace):
    """With `max_chunk_size` (keys_values' fine-tuning caches) a full chunk evicts the same tokens as without.
    A shorter chunk evicts the lowest slot indices among the `max_chunk_size` lowest-scoring slots."""
    g = torch.Generator().manual_seed(3)
    kv_heads, dim, slots, chunk = 2, 8, 40, 16
    layers = {
        top:
        EvictingLayer(
            EvictionConfig(
                policy='h2o', cache_length=slots, grace_period=grace, prefill_chunk_size=chunk, max_chunk_size=top), 0,
            200)
        for top in (None, chunk)
    }
    assert layers[chunk].cfg.max_forward_length == chunk

    def feed(layer, start, num, key, value, token_weights):
        position_ids = torch.arange(start, start + num)[None]
        layer.update(key, value, kwargs={'position_ids': position_ids})
        # The attention a token receives does not depend on the slot it sits in.
        layer.post_attention(None if token_weights is None else token_weights.gather(-1, layer.slot_pos))

    pos = 0
    for num in (slots, chunk, chunk, chunk):
        key = torch.randn(1, kv_heads, num, dim, generator=g)
        value = torch.randn(1, kv_heads, num, dim, generator=g)
        weights = torch.rand(1, kv_heads, 200, generator=g) if pos else None
        for layer in layers.values():
            feed(layer, pos, num, key, value, weights)
        pos += num
        # Same tokens in the cache; with a grace period the two orders also put them in different slots.
        for head in range(kv_heads):
            assert set(layers[None].slot_pos[0, head].tolist()) == set(layers[chunk].slot_pos[0, head].tolist())

    # A chunk of 5 tokens. The two caches hold the same tokens but in different slots, and score them by slot.
    num = 5
    layer = layers[chunk]
    scores = layer.scores[0, :, :slots - grace].clone()
    before = layer.slot_pos[0].clone()
    key = torch.randn(1, kv_heads, num, dim, generator=g)
    value = torch.randn(1, kv_heads, num, dim, generator=g)
    feed(layer, pos, num, key, value, torch.rand(1, kv_heads, 200, generator=g))
    for head in range(kv_heads):
        lowest = sorted(range(slots - grace), key=lambda slot: (scores[head, slot].item(), slot))[:chunk]
        kth = scores[head, lowest[-1]].item()
        ordered = sorted(slot for slot in lowest if scores[head, slot].item() < kth) + sorted(
            slot for slot in lowest if scores[head, slot].item() == kth)
        victims = {int(before[head, slot]) for slot in ordered[:num]}
        gone = set(before[head].tolist()) - set(layer.slot_pos[0, head].tolist())
        assert gone == victims
        # Not the lowest scores: the unsorted list is in slot order.
        by_score = {int(before[head, slot]) for slot in lowest[:num]}
        assert victims != by_score
        assert (layer.evict_at[0, head, sorted(victims)] == pos).all()


def test_max_chunk_size_as_in_keys_values():
    """Off above K // 2, no effect on `lastrec`, and it bounds the chunks after the first."""
    assert EvictionConfig(policy='h2o', cache_length=40, max_chunk_size=21).max_chunk_size is None
    assert EvictionConfig(policy='h2o', cache_length=40, max_chunk_size=20).max_chunk_size == 20
    assert EvictionConfig(policy='lastrec', cache_length=40, max_chunk_size=16).max_chunk_size is None
    cfg = EvictionConfig(policy='h2o', cache_length=40, prefill_chunk_size=16, max_chunk_size=8)
    assert cfg.chunk_sizes(70) == [40, 8, 8, 8, 6]
    with pytest.raises(ValueError, match='kv_max_chunk_size'):
        EvictionConfig(policy='h2o', cache_length=40, max_chunk_size=41)


def test_dense_layer_is_reported():
    model = tiny_model('qwen3')
    cfg = EvictionConfig(prefill_chunk_size=16, **CONFIGS['h2o'])
    model.config._attn_implementation = 'eager'
    try:
        with pytest.raises(RuntimeError, match='ran dense'):
            sft_forward(model, torch.tensor([random_prompt(100, 1)]), ChunkedEviction(cfg, [(0, 0, 100)], chunk=16))
    finally:
        model.config._attn_implementation = 'sdpa'


def test_argument_defaults_follow_keys_values_drivers():
    """SFT gets keys_values' fine-tuning cache (`max_chunk_size` = chunk size), GRPO its plain cache."""
    from swift.kv_evict.arguments import KVEvictArgumentsMixin
    args = KVEvictArgumentsMixin(kv_evict_policy='h2o', kv_cache_length=4096, kv_prefill_chunk_size=1024)
    assert args.get_eviction_config(supervised=True).max_chunk_size == 1024
    assert args.get_eviction_config().max_chunk_size is None
    assert not args.get_eviction_config().tf32_scores
    off = KVEvictArgumentsMixin(kv_evict_policy='h2o', kv_cache_length=4096, kv_max_chunk_size=0)
    assert off.get_eviction_config(supervised=True).max_chunk_size is None
    explicit = KVEvictArgumentsMixin(
        kv_evict_policy='h2o', kv_cache_length=4096, kv_max_chunk_size=512, kv_score_kernel='tf32')
    cfg = explicit.get_eviction_config()
    assert cfg.max_chunk_size == 512 and cfg.chunk_sizes(6000)[:3] == [4096, 512, 512] and cfg.tf32_scores
    lastrec = KVEvictArgumentsMixin(kv_evict_policy='lastrec', kv_cache_length=4096)
    assert lastrec.get_eviction_config(supervised=True).max_chunk_size is None
    assert KVEvictArgumentsMixin().get_eviction_config(supervised=True) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TF32 is a GPU matrix product')
def test_tf32_scores_on_half_precision_data():
    """On values with at most 11 significant bits, the tensor-core product gives float32 logits: the weights
    agree with the plain float32 kernel far below half precision."""
    g = torch.Generator().manual_seed(4)
    q = torch.randn(1, 8, 64, 32, generator=g).to(torch.bfloat16).cuda()
    k = torch.randn(1, 2, 300, 32, generator=g).to(torch.bfloat16).cuda()
    allowed = (torch.rand(1, 2, 64, 300, generator=g) > 0.1).cuda()
    allowed[..., 0] = True
    plain = slot_weights(q, k, allowed, 32**-0.5)
    fast = slot_weights(q, k, allowed, 32**-0.5, tf32=True)
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.testing.assert_close(fast, plain, rtol=1e-4, atol=1e-6)
    exact = slot_weights(q.double(), k.double(), allowed, 32**-0.5)
    assert ((plain.double() - exact).abs() / exact.abs().clamp(min=1e-12)).max() < 1e-4
