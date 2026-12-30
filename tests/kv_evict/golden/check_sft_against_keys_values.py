"""Compare supervised training through the evicting cache with keys_values, on a real checkpoint in float32.

The golden files are written by `kv_sft_reference.py` in a keys_values environment: for each cache configuration
and token sequence, the logits of keys_values' chunked evicting forward at every position, its eviction times,
its score buffers, the gradient of its next-token loss under Hugging Face parameter names, a short AdamW
trajectory and its timings.

Every sequence is checked twice:

(a) under the decisions keys_values recorded, replayed as the attention mask of our forward. Logits, loss and
    gradient must then agree to float32 rounding;
(b) with our own decisions, taken as `swift sft --kv_evict_policy ...` takes them (the model is fed the whole
    sequence with labels; keys_values is fed the sequence without its final token). Eviction times must be
    equal except where two slots have scores that agree to float32 rounding, which either implementation may
    rank either way (keys_values itself does so differently on CPU and GPU). The earliest difference is traced
    back to the scores keys_values stored, to show that it is such a tie.

Usage: check_sft_against_keys_values.py GOLDEN_DIR [--model Qwen/Qwen3-0.6B] [--device cuda] [--configs a,b]
Prints one line per check and exits non-zero if a tolerance is exceeded.
"""
import argparse
import glob
import json
import os
import sys
import time
import torch
from transformers import AutoModelForCausalLM

from swift.kv_evict import KV_EVICT_KEY, ChunkedEviction, EvictionConfig, ReplayBatch, dummy_attention_mask, install

POLICY = {'lastrec-default': 'lastrec', 'h2o-default': 'h2o', 'h2o-vlen-default': 'h2o_vlen'}
#: Two scores closer than this (relative) are a tie in float32 arithmetic for the purpose of ranking.
TIE = 1e-5


def eviction_config(cfg):
    kwargs = dict(
        policy=POLICY[cfg['kv_cache_name']], cache_length=cfg['cache_length'], prefill_chunk_size=cfg['chunk_size'])
    if kwargs['policy'] == 'lastrec':
        kwargs['init_grace_tokens'] = cfg.get('init_grace_tokens')
    else:
        kwargs['grace_period'] = cfg.get('grace_period') or 0
        if cfg.get('keep_initial_fraction') is not None:
            kwargs['keep_initial_fraction'] = cfg['keep_initial_fraction']
        kwargs['normalize_scores'] = bool(cfg.get('normalize_scores'))
        kwargs['max_chunk_size'] = cfg.get('max_chunk_size')
    return EvictionConfig(**kwargs)


def forward(model, seq, cfg, device, replay=None, chunk=None):
    """Final hidden states of the sequence, the loss keys_values reports, and the eviction times of every layer.

    The model is fed the whole sequence, as `swift sft` feeds it; the loss is the mean cross entropy over the
    positions keys_values scores. Logits are only formed where the loss needs them, which keeps a sequence of
    tens of thousands of tokens within memory; :func:`logit_error` compares the rest block by block.
    """
    ids = seq['tokens'].to(device)[None]
    first = int(seq.get('first_target_position', 0))
    kwargs = dict(input_ids=ids)
    state = replay
    if replay is None and cfg is not None:
        state = ChunkedEviction(cfg, [(0, 0, ids.shape[1])], chunk=chunk or cfg.prefill_chunk_size)
    if state is not None:
        state.begin_forward()
        kwargs.update(attention_mask=dummy_attention_mask(device), **{KV_EVICT_KEY: state})
    hidden = model.base_model(**kwargs).last_hidden_state[0]
    times = None
    if isinstance(state, ChunkedEviction):
        state.check_consumed(model.config.num_hidden_layers)
        times = torch.stack([state.records[layer][0] for layer in range(model.config.num_hidden_layers)])
    elif state is not None:
        state.check_consumed()
    logits = model.get_output_embeddings()(hidden[first:-1]).float()
    loss = torch.nn.functional.cross_entropy(logits, ids[0, first + 1:])
    return hidden.detach(), loss, times


@torch.no_grad()
def logit_error(model, hidden, gold_logits, offset, device, block=1024):
    """Largest absolute logit difference against keys_values and the share of positions with the same argmax."""
    head = model.get_output_embeddings()
    worst, same, count = 0.0, 0, gold_logits.shape[0]
    for start in range(0, count, block):
        gold = gold_logits[start:start + block].to(device)
        ours = head(hidden[offset + start:offset + start + gold.shape[0]]).float()
        worst = max(worst, (ours - gold).abs().max().item())
        same += int((ours.argmax(-1) == gold.argmax(-1)).sum())
    return worst, same / count


def gradient_error(model, golden_grad, device):
    """Relative L2 error of our gradient against keys_values' over all parameters, and the worst tensor.

    keys_values' LitGPT model does not tie the output layer to the embedding; the gradient of the tied Hugging
    Face weight is the sum of the two.
    """
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    num = den = 0.0
    worst = (0.0, '')
    for name, ref in golden_grad.items():
        ref = ref.to(device)
        if tied and name == 'lm_head.weight':
            continue
        if tied and name == 'model.embed_tokens.weight':
            ref = ref + golden_grad['lm_head.weight'].to(device)
        if name not in grads:
            raise KeyError(f'the golden file has a gradient for {name}, the model has no such parameter')
        diff = grads[name] - ref
        num += diff.pow(2).sum().item()
        den += ref.pow(2).sum().item()
        rel = (diff.norm() / ref.norm().clamp(min=1e-12)).item()
        if rel > worst[0]:
            worst = (rel, name)
    return (num / den)**0.5, worst, den**0.5


def earliest_difference(seq, mine, ref):
    """Trace the earliest differing eviction back to keys_values' scores.

    At the first chunk start where the two disagree, every layer and head saw the same inputs up to rounding, so
    the tokens one evicted and the other kept must have had (nearly) equal scores there. Returns the chunk
    start, the number of layer/heads differing at it, and the largest relative score gap between the tokens
    that were exchanged (None if the golden file has no scores).
    """
    differs = mine != ref
    starts = torch.where(differs, torch.minimum(mine, ref), torch.full_like(ref, 2**31))
    first = int(starts.min())
    bounds = [0]
    for size in seq['chunk_sizes']:
        bounds.append(bounds[-1] + size)
    chunk_index = bounds.index(first) - 1  # scores after the chunk that ends where the differing one starts
    scores = seq.get('scores_after_chunk')
    slots = seq['cache_token_pos_after_chunk'][chunk_index].long()
    gap, pairs = None, 0
    layer_heads = (starts == first).any(-1).nonzero().tolist()
    for layer, head in layer_heads:
        ours = set(((mine[layer, head] == first) & (ref[layer, head] != first)).nonzero().flatten().tolist())
        theirs = set(((ref[layer, head] == first) & (mine[layer, head] != first)).nonzero().flatten().tolist())
        if scores is None or not ours or not theirs:
            continue
        slot_of = {int(token): slot for slot, token in enumerate(slots[layer, head].tolist())}
        values = scores[chunk_index][layer, head]
        a = torch.tensor([float(values[slot_of[t]]) for t in sorted(ours)], dtype=torch.float64)
        b = torch.tensor([float(values[slot_of[t]]) for t in sorted(theirs)], dtype=torch.float64)
        # The exchanged tokens straddle the cut between evicted and kept: compare the extremes of the two sets.
        rel = (a.max() - b.min()).abs().max(
            ((b.max() - a.min()).abs())) / torch.cat([a, b]).abs().max().clamp(min=1e-30)
        gap = max(gap or 0.0, float(rel))
        pairs += len(ours)
    return first, len(layer_heads), pairs, gap


def trajectory_end(model, gold, traj, cfg, device, initial, tag, label, record):
    """Compare the parameters after the short training run with those keys_values ended with.

    Adam divides each gradient entry by its running magnitude, so entries near zero, whose sign is rounding
    noise in either implementation, move by a full step in one and not in the other. The comparison is
    therefore of the update as a whole, per tensor.
    """
    params = dict(model.named_parameters())
    worst = (0.0, '')
    for name, ref in traj.get('params_after', {}).items():
        if name in params and params[name].shape == ref.shape:
            delta_ref = ref.to(device) - initial[name]
            delta = params[name].detach() - initial[name]
            cosine = torch.nn.functional.cosine_similarity(
                delta.flatten().double(), delta_ref.flatten().double(), dim=0)
            worst = max(worst, (1.0 - cosine.item(), name))
    if worst[1]:
        record(tag, f'{label}: 1 - cosine of the parameter updates, worst tensor', worst[0], 1e-3, worst[1])
    if cfg is not None and 'loss_after_last_step' in traj:
        seq = gold['sequences'][traj.get('loss_after_last_step_sequence_index', 1)]
        with torch.no_grad():
            _, loss, _ = forward(model, seq, cfg, device)
        record(tag, f'{label}: |loss diff| after the last step', abs(loss.item() - traj['loss_after_last_step']), 2e-4,
               f'{loss.item():.6f} vs {traj["loss_after_last_step"]:.6f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('golden_dir')
    ap.add_argument('--model', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--configs', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--logit-tol', type=float, default=2e-3, help='max |logit difference| under equal decisions')
    ap.add_argument('--loss-tol', type=float, default=1e-5)
    ap.add_argument('--grad-tol', type=float, default=5e-4, help='relative L2 error of the gradient')
    ap.add_argument('--traj-tol', type=float, default=5e-5, help='loss difference along the AdamW run')
    ap.add_argument(
        '--tie-tol',
        type=float,
        default=TIE,
        help='relative gap below which two scores count as tied in float32; a model whose float32 '
        'forward is noisier (granite-4.2-8b: about 20 times) needs a larger value')
    args = ap.parse_args()
    install()
    dev = args.device
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    report, failed = [], False

    def record(config, check, value, limit, extra=''):
        nonlocal failed
        ok = value <= limit
        failed |= not ok
        report.append(dict(config=config, check=check, value=value, limit=limit, ok=ok, note=extra))
        print(
            f"{'ok  ' if ok else 'FAIL'} {config:18s} {check:52s} {value:.3e} (limit {limit:.0e}) {extra}", flush=True)

    def note(config, text, **data):
        report.append(dict(config=config, note=text, **data))
        print(f'     {config:18s} {text}', flush=True)

    dense_path = os.path.join(args.golden_dir, 'dense_forward.pt')
    if os.path.exists(dense_path) and not args.configs:
        dense = torch.load(dense_path, weights_only=True, mmap=True)
        for i, seq in enumerate(dense['sequences']):
            ids = seq['input_ids'][None].to(dev)
            with torch.no_grad():
                logits = model(input_ids=ids).logits[0]
            ref = seq['logits'].to(dev)
            record('dense', f'seq{i} ({ids.shape[1]} tokens) max |logit diff|', (logits - ref).abs().max().item(),
                   args.logit_tol,
                   f'argmax agreement {(logits.argmax(-1) == ref.argmax(-1)).float().mean().item():.4f}')

    for path in sorted(glob.glob(os.path.join(args.golden_dir, '*.pt'))):
        tag = os.path.basename(path)[:-3]
        if tag == 'dense_forward' or (args.configs and tag not in args.configs.split(',')):
            continue
        gold = torch.load(path, weights_only=True, mmap=True)
        gcfg = gold['config']
        cfg = eviction_config(gcfg)
        chunk = gcfg['chunk_size']
        note(tag, f'{cfg}')
        for i, seq in enumerate(gold['sequences']):
            model.load_state_dict(initial)
            model.zero_grad(set_to_none=True)
            length = seq['tokens'].shape[0]  # T; keys_values is fed T - 1 tokens
            gold_logits = seq['logits']
            offset = length - 1 - gold_logits.shape[0]  # logits may be stored for the positions with a target only

            # ---- (a) the decisions keys_values recorded
            recorded = seq['evicted_at'].long()
            recorded = torch.where((recorded < 0) | (recorded >= length - 1), torch.full_like(recorded, length),
                                   recorded)
            recorded = torch.cat([recorded, torch.full_like(recorded[..., :1], length)], dim=-1)
            replay = ReplayBatch(recorded[None].to(torch.int32).to(dev), impl='gather', chunk=chunk)
            hidden, loss, _ = forward(model, seq, None, dev, replay=replay)
            logit_diff, agree = logit_error(model, hidden, gold_logits, offset, dev)
            record(tag, f'seq{i} ({length} tok) keys_values decisions: max |logit diff|', logit_diff, args.logit_tol,
                   f'argmax agreement {agree:.4f}')
            record(tag, f'seq{i} keys_values decisions: |loss diff|', abs(loss.item() - seq['loss']), args.loss_tol,
                   f'{loss.item():.7f} vs {seq["loss"]:.7f}')
            if 'grad' in seq:
                loss.backward()
                err, worst, norm = gradient_error(model, seq['grad'], dev)
                record(tag, f'seq{i} keys_values decisions: gradient relative error', err, args.grad_tol,
                       f'worst tensor {worst[1]} {worst[0]:.1e}; |g| {norm:.4f}')
            model.zero_grad(set_to_none=True)
            del hidden, loss, replay

            # ---- (b) our own decisions
            for attempt in range(2):  # the second pass is timed
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                model.zero_grad(set_to_none=True)
                start = time.perf_counter()
                hidden, loss, times = forward(model, seq, cfg, dev)
                torch.cuda.synchronize()
                forward_s = time.perf_counter() - start
                loss.backward()
                torch.cuda.synchronize()
                step_s = time.perf_counter() - start
                peak = (torch.cuda.max_memory_allocated() - before) / 2**30
            ref = recorded.to(dev)
            mine = times.long()
            differing = int((mine != ref).sum())
            evicted = float((ref[..., :-1] < length).float().mean())
            record(tag, f'seq{i} own decisions: share of eviction times differing', differing / mine.numel(),
                   2e-3 if cfg.is_score_policy else 0.0, f'{differing} of {mine.numel()}; evicted {evicted:.2f}')
            logit_diff, agree = logit_error(model, hidden, gold_logits, offset, dev)
            loss_diff = abs(loss.item() - seq['loss'])
            if differing == 0:
                record(tag, f'seq{i} own decisions: max |logit diff|', logit_diff, args.logit_tol,
                       f'argmax agreement {agree:.4f}')
                record(tag, f'seq{i} own decisions: |loss diff|', loss_diff, args.loss_tol,
                       f'{loss.item():.7f} vs {seq["loss"]:.7f}')
                if 'grad' in seq:
                    err, worst, norm = gradient_error(model, seq['grad'], dev)
                    record(tag, f'seq{i} own decisions: gradient relative error', err, args.grad_tol,
                           f'worst tensor {worst[1]} {worst[0]:.1e}')
            else:
                first, heads, pairs, gap = earliest_difference(seq, mine.cpu()[..., :-1], ref.cpu()[..., :-1])
                if gap is not None:
                    record(
                        tag, f'seq{i} earliest difference: relative score gap', gap, args.tie_tol,
                        f'at token {first}: {pairs} tokens exchanged in {heads} of {mine.shape[0] * mine.shape[1]} '
                        'layer/heads')
                err = gradient_error(model, seq['grad'], dev)[0] if 'grad' in seq else float('nan')
                note(
                    tag, f'seq{i} after the tie: max |logit diff| {logit_diff:.2e}, argmax agreement {agree:.4f}, '
                    f'|loss diff| {loss_diff:.2e}, gradient relative error {err:.2e}',
                    logit_diff=logit_diff,
                    loss_diff=loss_diff,
                    grad_err=err)
            model.zero_grad(set_to_none=True)
            del hidden, loss, times
            timing = seq.get('timing')
            if timing:
                # The same step as ms-swift runs it by default: layers recomputed in the backward pass.
                model.train()
                model.gradient_checkpointing_enable()
                for attempt in range(2):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    _, loss, _ = forward(model, seq, cfg, dev)
                    loss.backward()
                    torch.cuda.synchronize()
                    gc_step_s = time.perf_counter() - start
                    gc_peak = (torch.cuda.max_memory_allocated() - before) / 2**30
                    model.zero_grad(set_to_none=True)
                    del loss
                model.gradient_checkpointing_disable()
                model.eval()
                kv = timing['forward_backward_train']
                note(
                    tag, f'seq{i} training step: {step_s:.3f} s (forward {forward_s:.3f}), peak +{peak:.2f} GiB; '
                    f'with gradient checkpointing {gc_step_s:.3f} s, peak +{gc_peak:.2f} GiB | keys_values '
                    f'{kv["seconds"]:.2f} s, peak +{kv["cuda_peak_allocated_increment_gb"]:.2f} GiB '
                    f'({kv["seconds"] / gc_step_s:.1f}x)',
                    step_s=step_s,
                    forward_s=forward_s,
                    peak_gib=peak,
                    gc_step_s=gc_step_s,
                    gc_peak_gib=gc_peak,
                    kv_step_s=kv['seconds'],
                    kv_peak_gib=kv['cuda_peak_allocated_increment_gb'])

        # ---- a short training run with the optimizer keys_values used
        # keys_values keeps the output layer and the embedding as two parameters. The files hold its own run
        # ("untied") and, for models whose Hugging Face checkpoint ties the two, a run with them tied.
        tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
        traj = (gold.get('trajectory') or {}).get('tied' if tied else 'untied')
        if traj:
            model.load_state_dict(initial)
            model.train()
            opt = gold['optimizer']
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=opt['lr'],
                weight_decay=opt['weight_decay'],
                betas=tuple(opt['betas']),
                eps=opt['eps'])
            losses, same = [], []
            for step, index in enumerate(traj['batch_sequence_index']):
                seq = gold['sequences'][index]
                length = seq['tokens'].shape[0]
                optimizer.zero_grad(set_to_none=True)
                _, loss, times = forward(model, seq, cfg, dev)
                losses.append(loss.item())
                loss.backward()
                optimizer.step()
                if 'evicted_at_per_step' in traj:
                    ref = traj['evicted_at_per_step'][step].long()
                    ref = torch.where((ref < 0) | (ref >= length - 1), torch.full_like(ref, length), ref)
                    same.append(int((times.long().cpu()[..., :-1] != ref).sum()))
            diffs = [abs(a - b) for a, b in zip(losses, traj['loss_before_step'])]
            # Without the per-step decisions of keys_values, only `lastrec` is known to take the same ones.
            identical = sum(same) == 0 if same else not cfg.is_score_policy
            record(
                tag, f'{len(losses)}-step AdamW, own decisions: max |loss diff| before a step', max(diffs),
                args.traj_tol if identical else 100 * args.traj_tol, 'ours ' + ' '.join(f'{x:.5f}'
                                                                                        for x in losses) + ' | kv '
                + ' '.join(f'{x:.5f}'
                           for x in traj['loss_before_step']) + f' | eviction times differing per step {same}')
            if identical:
                trajectory_end(model, gold, traj, cfg, dev, initial, tag, 'own decisions', record)

            # The same run under the decisions keys_values took at every step: the optimizer path alone.
            if 'evicted_at_per_step' in traj and cfg.is_score_policy:
                model.load_state_dict(initial)
                model.train()
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=opt['lr'],
                    weight_decay=opt['weight_decay'],
                    betas=tuple(opt['betas']),
                    eps=opt['eps'])
                losses = []
                for step, index in enumerate(traj['batch_sequence_index']):
                    seq = gold['sequences'][index]
                    length = seq['tokens'].shape[0]
                    ref = traj['evicted_at_per_step'][step].long()
                    ref = torch.where((ref < 0) | (ref >= length - 1), torch.full_like(ref, length), ref)
                    ref = torch.cat([ref, torch.full_like(ref[..., :1], length)], dim=-1)
                    replay = ReplayBatch(ref[None].to(torch.int32).to(dev), impl='gather', chunk=chunk)
                    optimizer.zero_grad(set_to_none=True)
                    _, loss, _ = forward(model, seq, None, dev, replay=replay)
                    losses.append(loss.item())
                    loss.backward()
                    optimizer.step()
                diffs = [abs(a - b) for a, b in zip(losses, traj['loss_before_step'])]
                record(tag, f'{len(losses)}-step AdamW, keys_values decisions: max |loss diff|', max(diffs),
                       args.traj_tol, 'ours ' + ' '.join(f'{x:.5f}' for x in losses))
                trajectory_end(model, gold, traj, None, dev, initial, tag, 'keys_values decisions', record)
            model.eval()
    if args.out:
        json.dump(report, open(args.out, 'w'), indent=1)
    print('FAILED' if failed else 'ALL WITHIN TOLERANCE')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
