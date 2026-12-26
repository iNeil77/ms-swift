"""CPU-only checks for the GKD EMA teacher and regular-text (``distill: false``) rows."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace

from swift.rl_core.data import GKDSample, is_text_row
from swift.rl_core.resample import resample_encode_failed_inputs
from swift.rlhf_trainers.gkd_loss import cross_entropy_sum
from swift.rlhf_trainers.gkd_trainer import (EMATeacherCallback, build_ema_teacher, ema_update, row_token_mask,
                                             trim_token_mask)
from swift.trainers.mixin import SwiftMixin


def _student(dtype=torch.float32):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4)).to(dtype)
    model[0].bias.requires_grad_(False)  # a frozen weight, as with partially frozen models
    return model


def test_ema_teacher_is_frozen_float32_copy():
    student = _student(torch.bfloat16)
    teacher = build_ema_teacher(student)
    assert not teacher.training
    assert all(not p.requires_grad for p in teacher.parameters())
    assert all(p.dtype == torch.float32 for p in teacher.parameters())
    for p_s, p_t in zip(student.parameters(), teacher.parameters()):
        assert p_t is not p_s
        torch.testing.assert_close(p_t, p_s.float())


def test_ema_update_matches_closed_form_and_skips_frozen_weights():
    student = _student()
    teacher = build_ema_teacher(student)
    decay = 0.9
    expected = {n: p.detach().clone() for n, p in teacher.named_parameters()}
    for step in range(5):
        with torch.no_grad():
            for p in student.parameters():
                p.add_(torch.full_like(p, 0.1 * (step + 1)))  # also moves the frozen weight
        ema_update(teacher, student, decay)
        for name, p in student.named_parameters():
            if p.requires_grad:
                expected[name] = decay * expected[name] + (1 - decay) * p.detach()
    for name, p in teacher.named_parameters():
        torch.testing.assert_close(p, expected[name])
    # The frozen weight is not averaged: it keeps the value copied at start.
    assert not torch.equal(teacher[0].bias, student[0].bias)


def test_ema_update_matches_weights_through_wrapper_modules():
    """FSDP activation checkpointing wraps the student's layers but not the frozen teacher's."""

    class Wrapper(nn.Module):

        def __init__(self, module):
            super().__init__()
            self._checkpoint_wrapped_module = module

    student = _student()
    teacher = build_ema_teacher(student)
    student[1] = Wrapper(student[1])
    assert '1._checkpoint_wrapped_module.weight' in dict(student.named_parameters())
    with torch.no_grad():
        student[1]._checkpoint_wrapped_module.weight.add_(1.0)
    ema_update(teacher, student, 0.0)
    torch.testing.assert_close(teacher[1].weight, student[1]._checkpoint_wrapped_module.weight)


def test_float32_teacher_tracks_a_bfloat16_student():
    """The reason the average is kept in float32: at decay 0.999 a bfloat16 average cannot move."""
    student = _student(torch.bfloat16)
    teacher = build_ema_teacher(student)
    half_teacher = build_ema_teacher(student).to(torch.bfloat16)
    start = teacher[1].weight.clone()
    with torch.no_grad():
        student[1].weight.add_(0.5)
    for _ in range(50):
        ema_update(teacher, student, 0.999)
        ema_update(half_teacher, student, 0.999)
    moved = (teacher[1].weight - start).abs().mean()
    torch.testing.assert_close(moved, torch.tensor(0.5 * (1 - 0.999**50)), rtol=5e-2, atol=0)
    half_moved = (half_teacher[1].weight.float() - start).abs().mean()
    assert half_moved < 0.5 * moved  # most bfloat16 updates round away


def test_callback_updates_every_n_steps_and_hard_syncs_with_zero_decay():
    student = _student()
    trainer = SimpleNamespace(teacher_ema_update_steps=3, teacher_ema_decay=0.0, calls=0)
    teacher = build_ema_teacher(student)

    def update():
        trainer.calls += 1
        ema_update(teacher, student, trainer.teacher_ema_decay)

    trainer.update_ema_teacher = update
    callback = EMATeacherCallback(trainer)
    for step in range(1, 8):
        with torch.no_grad():
            student[1].weight.add_(1.0)
        callback.on_step_end(None, SimpleNamespace(global_step=step), None)
        if step % 3 == 0:  # decay 0: the teacher is the student at every sync point
            torch.testing.assert_close(teacher[1].weight, student[1].weight)
        else:
            assert not torch.equal(teacher[1].weight, student[1].weight)
    assert trainer.calls == 2


def test_is_text_row_and_sample_field():
    assert not is_text_row(None) and not is_text_row(True) and not is_text_row('true')
    assert is_text_row(False) and is_text_row(0) and is_text_row('False')
    row = {'messages': [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}], 'distill': False}
    sample = GKDSample.from_row(row)
    assert sample.is_text_row and 'distill' not in sample.extra
    assert 'distill' not in sample.to_template_dict()
    assert not GKDSample.from_row({'messages': row['messages']}).is_text_row


def test_row_token_mask_layouts():
    flags = [False, True, False]
    # one row per sample
    mask = row_token_mask({'input_ids': torch.zeros(3, 5, dtype=torch.long)}, flags)
    assert mask.tolist() == [[False] * 5, [True] * 5, [False] * 5]
    # padding-free: three samples of length 2, 3, 1 concatenated, position ids restart per sample
    position_ids = torch.tensor([[0, 1, 0, 1, 2, 0]])
    mask = row_token_mask({'input_ids': torch.zeros(1, 6, dtype=torch.long), 'position_ids': position_ids}, flags)
    assert mask.tolist() == [[False, False, True, True, True, False]]


def _prepare_logits_to_keep(inputs):
    stub = SimpleNamespace(
        template=SimpleNamespace(sequence_parallel_size=1), args=SimpleNamespace(tuner_backend='peft'))
    SwiftMixin.prepare_logits_to_keep(stub, inputs)


def test_trim_token_mask_follows_prepare_logits_to_keep():
    """``prepare_logits_to_keep`` trims ``loss_scale`` exactly like the labels, which gives a reference."""
    cases = [
        # single row (padding-free): labels are reduced to their supervised positions
        (torch.tensor([[-100, 5, 6, -100, -100, 7, 8, 9]]), torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.bool)),
        # several rows: a trailing slice is kept
        (torch.tensor([[-100, -100, 5, 6], [-100, -100, 7, 8]]), torch.tensor([[1] * 4, [0] * 4], dtype=torch.bool)),
    ]
    for labels, mask in cases:
        inputs = {'labels': labels.clone(), 'loss_scale': mask.float()}
        _prepare_logits_to_keep(inputs)
        trimmed = trim_token_mask(mask, labels, inputs)
        assert trimmed.shape == inputs['labels'].shape
        assert trimmed.tolist() == (inputs['loss_scale'] > 0).tolist()
    assert trim_token_mask(mask, labels, {'labels': labels}) is mask  # no trimming applied


def test_cross_entropy_sum_matches_torch():
    torch.manual_seed(0)
    logits, targets = torch.randn(37, 11).to(torch.bfloat16), torch.randint(0, 11, (37, ))
    expected = F.cross_entropy(logits.float(), targets, reduction='sum')
    torch.testing.assert_close(cross_entropy_sum(logits, targets, chunk_size=8), expected)
    assert cross_entropy_sum(logits[:0], targets[:0]).item() == 0


def test_resample_strips_responses_per_row():
    template = SimpleNamespace(encode=lambda item: None)

    def rows():
        messages = [dict(role='user', content='q'), dict(role='assistant', content='a')]
        return [dict(messages=[dict(m) for m in messages], distill=d) for d in (None, False, True)]

    out = resample_encode_failed_inputs(
        template, iter([]), rows(), strip_response=lambda row: not is_text_row(row.get('distill')))
    assert [len(row['messages']) for row in out] == [1, 2, 1]  # only the text row keeps its response
    assert [len(row['messages']) for row in resample_encode_failed_inputs(template, iter([]), rows())] == [1, 1, 1]
    kept = resample_encode_failed_inputs(template, iter([]), rows(), strip_response=False)
    assert [len(row['messages']) for row in kept] == [2, 2, 2]


def test_pack_indices_respects_both_budgets():
    from swift.rlhf_trainers.gkd_packing import pack_indices

    # (student, teacher): distilled rows are longer for the teacher, text rows cost the teacher nothing
    lengths = [(40, 90), (30, 60), (50, 0), (20, 0), (10, 35), (200, 0), (5, 150), (-1, -1), (60, 0)]
    packs, dropped = pack_indices(lengths, budget=100)
    assert sorted(dropped) == [5, 6, 7]  # over budget on their own, or not encodable
    assert sorted(i for pack in packs for i in pack) == [0, 1, 2, 3, 4, 8]
    for pack in packs:
        assert sum(lengths[i][0] for i in pack) <= 100 and sum(lengths[i][1] for i in pack) <= 100
    # text rows fill the student budget that the teacher-bound packs leave free
    assert any({0, 2} <= set(pack) or {0, 8} <= set(pack) for pack in packs)


def test_cached_rows_are_measured_without_tokenizing_and_packed():
    from datasets import Dataset

    from swift.rlhf_trainers.gkd_packing import PACKED_ROWS_KEY, GKDPackingDataset, compute_lengths

    messages = [dict(role='user', content='q'), dict(role='assistant', content='a')]
    dataset = Dataset.from_list([dict(messages=messages, lengths=[n], distill=False) for n in (30, 50, 40, 70)])

    class NoTokenizer:  # any attempt to encode fails the test

        def encode(self, *args, **kwargs):
            raise AssertionError('cached regular-text rows must not be tokenized')

    assert compute_lengths(dataset, NoTokenizer()) == [(30, 0), (50, 0), (40, 0), (70, 0)]
    packed = GKDPackingDataset.from_dataset(dataset, NoTokenizer(), packing_length=100)
    assert sorted(len(packed[i][PACKED_ROWS_KEY]) for i in range(len(packed))) == [2, 2]
    assert sorted(row['lengths'][0] for i in range(len(packed))
                  for row in packed[i][PACKED_ROWS_KEY]) == [30, 40, 50, 70]


def test_tokenized_rows_become_regular_text_samples():
    row = {'input_ids': [1, 2, 3, 4], 'labels': [-100, 2, 3, 4], 'messages': None, '_pack': '0:3'}
    sample = GKDSample.from_row(row)
    assert sample.is_pre_encoded and sample.is_text_row and not sample.build_teacher_view()
    assert sample.encoded == {'input_ids': [1, 2, 3, 4], 'labels': [-100, 2, 3, 4], 'length': 4}
    assert sample.extra['_pack'] == '0:3'
    assert not GKDSample.from_row({'messages': [dict(role='user', content='q')]}).is_pre_encoded
