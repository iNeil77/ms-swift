# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import inspect
import os
import random
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import trl
from accelerate.utils import gather_object, is_peft_model
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from packaging import version
from transformers import PreTrainedModel, Trainer, TrainerCallback
from trl import SFTTrainer as HFSFTTrainer
from trl.trainer.utils import RepeatSampler
from typing import Any, Dict, List, Optional, Union

from swift.rl_core.data import GKDBatch, GKDSample, is_text_row
from swift.rlhf_trainers.gkd_helpers import (assemble_teacher_output, build_teacher_requests, encode_gkd_samples,
                                             fetch_teacher_parsed_by_routing)
from swift.rlhf_trainers.gkd_loss import DataSource, TeacherOutput, cross_entropy_sum, gkd_loss
from swift.rlhf_trainers.gkd_packing import PACK_ID_KEY, PACKED_ROWS_KEY, is_pre_encoded
from swift.sequence_parallel import sequence_parallel
from swift.template import TemplateInputs
from swift.trainers import SwiftMixin, disable_gradient_checkpointing
from swift.utils import (JsonlWriter, get_logger, is_swanlab_available, is_wandb_available, remove_response,
                         swanlab_get_run, to_device)
from .rollout_mixin import DataType, RolloutTrainerMixin
from .utils import _ForwardRedirection, get_gather_if_zero3_context, identity_data_collator, profiling_decorator

try:
    from liger_kernel.chunked_loss import LigerFusedLinearJSDLoss
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    _liger_kernel_available = True
except ImportError:
    _liger_kernel_available = False

if version.parse(trl.__version__) >= version.parse('0.26.0'):
    from trl.experimental.gkd import GKDTrainer as HFGKDTrainer
else:
    from trl import GKDTrainer as HFGKDTrainer

del HFGKDTrainer.__init__
del HFSFTTrainer.__init__

logger = get_logger()
if is_wandb_available():
    import wandb
if is_swanlab_available():
    import swanlab


class EMATeacherCallback(TrainerCallback):
    """Moves the EMA teacher towards the student after optimizer steps."""

    def __init__(self, trainer: 'GKDTrainer'):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step > 0:
            logger.warning('The EMA teacher is not stored in checkpoints: after resuming at step '
                           f'{state.global_step} it restarts from the resumed student weights.')

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.trainer.teacher_ema_update_steps == 0:
            self.trainer.update_ema_teacher()


def build_ema_teacher(student: nn.Module) -> nn.Module:
    """Frozen copy of the student that will hold the exponential moving average of its weights.

    The copy is kept in float32 whenever the student is not quantized. A half-precision average
    cannot move: with a decay of 0.999 each update changes a weight by about 1e-3 of the gap
    between student and teacher, far below the ~4e-3 relative resolution of bfloat16, so the
    update would round away and the teacher would stay at its initial weights.
    """
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    if not getattr(student, 'is_quantized', False):
        teacher.float()
    return teacher


def _reshard_fsdp2(model: nn.Module) -> None:
    """Put every FSDP2 module of ``model`` back into its sharded state (no-op without FSDP2).

    FSDP2 keeps a module's root-level weights unsharded after a forward that is not followed by
    a backward, which is always the case for a frozen teacher. The EMA update works on shards.
    """
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        return
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


def _canonical_param_name(name: str) -> str:
    """Parameter name without wrapper segments that only one of student/teacher may carry.

    FSDP activation checkpointing wraps the trainable student's layers (``_checkpoint_wrapped_module``)
    but not the frozen teacher's, and ``torch.compile`` prefixes ``_orig_mod``.
    """
    return name.replace('._checkpoint_wrapped_module', '').replace('_orig_mod.', '')


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's storage of a weight: the local shard under FSDP2 (DTensor), the tensor itself otherwise."""
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> Optional[torch.Tensor]:
    """In place ``teacher = decay * teacher + (1 - decay) * student`` over the trainable weights.

    Frozen student weights never change, so the copy made at start is already their average.
    Under FSDP2 teacher and student are sharded the same way and each rank averages its own shard.

    Returns:
        The relative distance ``|teacher - student| / |student|`` on the first trainable weight
        after the update (a cheap indicator of how far the teacher trails), or None.
    """
    student_params = {_canonical_param_name(name): param for name, param in student.named_parameters()}
    gap = None
    for name, teacher_param in teacher.named_parameters():
        student_param = student_params[_canonical_param_name(name)]
        if not student_param.requires_grad:
            continue
        teacher_local = _local_tensor(teacher_param)
        student_local = _local_tensor(student_param.detach()).to(device=teacher_local.device, dtype=teacher_local.dtype)
        assert teacher_local.shape == student_local.shape, (name, teacher_local.shape, student_local.shape)
        teacher_local.lerp_(student_local, 1.0 - decay)
        if gap is None and student_local.numel() > 0:
            gap = (teacher_local - student_local).norm() / student_local.norm().clamp(min=1e-12)
    return gap


def row_token_mask(encoded: Dict[str, Any], row_flags: List[bool]) -> torch.Tensor:
    """Expand per-row flags to a token mask shaped like the collated ``input_ids``.

    Handles the two layouts the template collator produces: one row per sample, and
    padding-free, where all samples are concatenated into a single row whose position ids
    restart at every sample.
    """
    input_ids = encoded['input_ids']
    flags = torch.tensor(row_flags, dtype=torch.bool, device=input_ids.device)
    if input_ids.shape[0] == len(row_flags):
        return flags[:, None].expand_as(input_ids)
    position_ids = encoded.get('text_position_ids')
    if position_ids is None:
        position_ids = encoded.get('position_ids')
    if input_ids.shape[0] != 1 or position_ids is None or position_ids.shape != input_ids.shape:
        raise NotImplementedError('Regular-text rows (`distill: false`) cannot be located in this batch layout: '
                                  f'input_ids {tuple(input_ids.shape)} for {len(row_flags)} rows.')
    row_index = (position_ids == 0).cumsum(-1) - 1
    if int(row_index.max()) + 1 != len(row_flags):
        raise ValueError(f'Found {int(row_index.max()) + 1} packed rows in position_ids, expected {len(row_flags)}.')
    return flags[row_index]


def trim_token_mask(mask: torch.Tensor, full_labels: torch.Tensor, inputs: Dict[str, Any]) -> torch.Tensor:
    """Apply to ``mask`` the trimming ``prepare_logits_to_keep`` applied to ``inputs['labels']``."""
    logits_to_keep = inputs.get('logits_to_keep')
    if logits_to_keep is None:
        return mask
    if torch.is_tensor(logits_to_keep):
        # Single-row mode: labels were reduced to their supervised positions plus one leading pad.
        return F.pad(mask[:, (full_labels != -100)[0]], (1, 0), value=False)
    return mask[:, -logits_to_keep:]


def sp_local_targets(inputs: Dict[str, Any], token_mask: Optional[torch.Tensor] = None):
    """Point sequence parallel at ``inputs`` and return this rank's targets for it.

    Returns the shard of the next-token labels held by this rank (already shifted, as in the
    SFT sequence-parallel path) and, if given, the matching shard of ``token_mask``. The module
    level sequence-parallel state is left describing ``inputs``, which is what the model's
    pre-forward hook reads to split the sequence.
    """
    position_ids = inputs.get('text_position_ids')
    if position_ids is None:
        position_ids = inputs['position_ids']
    sequence_parallel.extra_kwargs['text_position_ids'] = position_ids.clone()
    sequence_parallel.extra_kwargs['input_ids'] = inputs['input_ids'].clone()
    mask = None if token_mask is None else token_mask.to(torch.float32)
    # `loss_scale` is padded, shifted and split exactly like the labels, so it carries the mask.
    _, _, labels, _, _, mask, _ = sequence_parallel.pad_and_split_inputs(
        None, None, inputs['labels'], None, None, mask, real_position_ids=position_ids)
    return labels, (None if mask is None else mask > 0.5)


def sp_gather_rows(rows: torch.Tensor) -> torch.Tensor:
    """Concatenate ``[n_rank, H]`` row blocks from every rank of the sequence-parallel group, in rank order."""
    group, size, rank = sequence_parallel.sp_group, sequence_parallel.sp_world_size, sequence_parallel.sp_rank
    counts = torch.zeros(size, dtype=torch.long, device=rows.device)
    counts[rank] = rows.shape[0]
    dist.all_reduce(counts, group=group)
    padded = rows.new_zeros((int(counts.max()), rows.shape[1]))
    padded[:rows.shape[0]] = rows
    gathered = [torch.empty_like(padded) for _ in range(size)]
    dist.all_gather(gathered, padded, group=group)
    return torch.cat([block[:int(count)] for block, count in zip(gathered, counts)])


def sp_rank_offset(count: torch.Tensor) -> int:
    """Number of items held by the lower ranks of the sequence-parallel group, given this rank's ``count``."""
    size, rank = sequence_parallel.sp_world_size, sequence_parallel.sp_rank
    counts = torch.zeros(size, dtype=torch.long, device=count.device)
    counts[rank] = count
    dist.all_reduce(counts, group=sequence_parallel.sp_group)
    return int(counts[:rank].sum())


class GKDTrainer(RolloutTrainerMixin, SwiftMixin, HFGKDTrainer):

    sample_cls = GKDSample

    def __init__(self, model: Optional[Union[PreTrainedModel, nn.Module, str]] = None, *_args, **kwargs):
        self.vllm_client = kwargs.pop('vllm_client', None)
        self.gkd_logits_topk = kwargs.pop('gkd_logits_topk', None)
        self._pop_teacher_kwargs(kwargs)  # teacher kwargs (shared with GRPO via RolloutTrainerMixin)
        args = kwargs['args']
        self.teacher_ema_decay = getattr(args, 'teacher_ema_decay', None)
        self.teacher_ema_update_steps = getattr(args, 'teacher_ema_update_steps', 1)
        self._ema_autocast_dtype = None
        if self.teacher_ema_decay is not None:
            self._init_ema_teacher(model)
        super().__init__(model, None, *_args, **kwargs)
        self.lmbda = args.lmbda
        self.temperature = args.temperature
        self._metrics = {'train': defaultdict(list), 'eval': defaultdict(list)}
        self._total_train_tokens = 0

        # Initialize logging components
        self._prepare_logging()

        self._setup_teacher()
        if self.teacher_ema_decay is not None:
            self.add_callback(EMATeacherCallback(self))

        # Initialize liger loss after resolving the teacher mode
        self._prepare_liger_loss()

        # Initialize rollout infrastructure for vLLM support
        self.prepare_rollout()

        # Initialize resample data iterator for truncation_strategy 'raise'('delete')
        if self.template.truncation_strategy == 'raise':
            self._prepare_resample_data_iterator()

        self._step = 0
        self._buffered_inputs = None

        # Sequence parallel: every rank of a group works on the same micro-batch, one shard each.
        # As in GRPO, the rows of the whole group are gathered and consumed over `sp` times as
        # many micro-steps, with gradient accumulation scaled to keep the effective batch.
        self._sp_size = 1
        if self.template.sequence_parallel_size > 1:
            if sequence_parallel.rp_world_size > 1:
                raise NotImplementedError(
                    'GKD supports Ulysses sequence parallel only. sequence_parallel_size='
                    f'{sequence_parallel.world_size} with {sequence_parallel.num_heads} attention heads needs ring '
                    f'attention (rp_world_size={sequence_parallel.rp_world_size}); use a size that divides the heads.')
            if not self.use_liger_gkd_loss:
                raise ValueError('GKD with sequence parallel requires the fused loss (--use_liger_kernel true).')
            self._sp_size = sequence_parallel.world_size
            self.args.gradient_accumulation_steps = self.args.gradient_accumulation_steps * self._sp_size

    def _get_data_collator(self, args, template):
        return identity_data_collator

    def _get_train_sampler(self, train_dataset=None):
        return RepeatSampler(
            data_source=train_dataset or self.train_dataset,
            mini_repeat_count=1,
            batch_size=self.args.generation_batch_size,
            repeat_count=self.args.steps_per_generation * max(1, self.template.sequence_parallel_size),
            shuffle=getattr(self, 'shuffle_dataset', True),
            seed=self.args.seed,
        )

    def get_train_dataloader(self):
        return self._get_dataloader(
            dataset=self.train_dataset,
            description='Training',
            batch_size=self._train_batch_size * self.args.steps_per_generation,
            sampler_fn=self._get_train_sampler,
            is_training=True,
        )

    def _init_ema_teacher(self, model) -> None:
        """Create the EMA teacher from the student before the trainer prepares its models."""
        if self._teacher_model is not None or self.teacher_model_server is not None \
                or self._teacher_use_disable_adapter:
            raise ValueError('teacher_ema_decay cannot be combined with another teacher source.')
        if not isinstance(model, nn.Module):
            raise ValueError('teacher_ema_decay requires an instantiated student model.')
        self._teacher_model = build_ema_teacher(model)
        student_dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
        teacher_dtype = next((p.dtype for p in self._teacher_model.parameters() if p.is_floating_point()),
                             torch.float32)
        if student_dtype in (torch.bfloat16, torch.float16) and teacher_dtype == torch.float32:
            # Run the float32 teacher at the student's precision, also when AMP is off.
            self._ema_autocast_dtype = student_dtype
        logger.info(f'EMA teacher enabled: decay={self.teacher_ema_decay}, '
                    f'update every {self.teacher_ema_update_steps} step(s), weights in {teacher_dtype}.')

    def update_ema_teacher(self) -> None:
        """One EMA step of the teacher towards the current student weights."""
        teacher = self.accelerator.unwrap_model(self.teacher_model)
        student = self.accelerator.unwrap_model(self.model)
        if self.is_fsdp_enabled:
            _reshard_fsdp2(teacher)
            _reshard_fsdp2(student)
        gap = ema_update(teacher, student, self.teacher_ema_decay)
        if gap is not None:
            self.custom_metrics['train']['ema_teacher_gap'].update(gap)

    def _compute_jsd_sums(self, student_logits, teacher_output: TeacherOutput, labels):
        """Unnormalized JSD total and the number of positions it covers."""
        shifted_labels = torch.roll(labels, shifts=-1, dims=1)
        teacher_output.labels = torch.roll(teacher_output.labels, shifts=-1, dims=1)
        if self.gkd_logits_topk is not None:
            teacher_output = teacher_output.to_topk(self.gkd_logits_topk)
        return gkd_loss(student_logits, teacher_output, shifted_labels, self.beta, self.temperature)

    def _compute_jsd_loss(self, student_logits, teacher_output: TeacherOutput, labels):
        """Compute JSD loss. teacher_output.labels is always set (equals student labels when non-OPSD)."""
        total, num_valid = self._compute_jsd_sums(student_logits, teacher_output, labels)
        if num_valid == 0:
            return total * 0
        return total / num_valid

    def _teacher_forward(self, model, teacher_fwd_inputs):
        """No-grad teacher forward for the local teacher modes (self-distillation, frozen copy, EMA)."""
        if self._is_self_distillation:
            adapter_ctx = (
                self.accelerator.unwrap_model(model).disable_adapter()
                if self._teacher_use_disable_adapter else nullcontext())
            with torch.no_grad(), adapter_ctx, \
                    disable_gradient_checkpointing(model, self.args.gradient_checkpointing_kwargs):
                return model(**teacher_fwd_inputs)
        assert self.teacher_model is not None
        load_context = (self.load_teacher_model_context() if self.args.offload_teacher_model else nullcontext())
        autocast_ctx = nullcontext()
        if self._ema_autocast_dtype is not None:
            autocast_ctx = torch.autocast(device_type=self.accelerator.device.type, dtype=self._ema_autocast_dtype)
        with torch.no_grad(), load_context, autocast_ctx, disable_gradient_checkpointing(
                self.teacher_model, self.args.gradient_checkpointing_kwargs):
            return self.teacher_model(**teacher_fwd_inputs)

    def _mixed_loss(self, outputs_student, teacher_out_fn, labels, teacher_labels, text_mask, teacher_text_mask,
                    data_source):
        """Loss for a micro-batch that contains regular-text rows next to (or instead of) distilled rows.

        Distilled rows keep the usual objective, JSD plus ``sft_alpha`` cross-entropy on off-policy
        data. Regular-text rows contribute ``text_alpha`` cross-entropy only. Both parts are summed
        over tokens and divided by the total number of supervised tokens, so every token of the
        micro-batch weighs the same and the result equals the usual loss when no text row is present.
        """
        logits = outputs_student.logits
        shifted_labels = torch.roll(labels, shifts=-1, dims=1)
        # The mask is rolled like the labels so each position is classified by its target token.
        target_is_text = torch.roll(text_mask, shifts=-1, dims=1)
        valid = shifted_labels != -100
        text_tokens = valid & target_is_text
        distill_tokens = valid & ~target_is_text
        num_text, num_distill = text_tokens.sum(), distill_tokens.sum()
        num_total = (num_text + num_distill).clamp(min=1)
        metrics = self.custom_metrics['train' if self.model.training else 'eval']

        loss = logits.new_zeros((), dtype=torch.float32)
        if num_distill > 0:
            teacher_out = teacher_out_fn()
            if teacher_text_mask is not None:
                teacher_out.labels = teacher_labels.masked_fill(teacher_text_mask, -100)
            kd_total, num_kd = self._compute_jsd_sums(logits, teacher_out, labels.masked_fill(text_mask, -100))
            distill_loss = kd_total / num_kd.clamp(min=1)
            metrics['kd_loss'].update(distill_loss.detach())
            if self.args.sft_alpha > 0 and data_source != DataSource.STUDENT:
                sft_loss = cross_entropy_sum(logits[distill_tokens], shifted_labels[distill_tokens]) / num_distill
                metrics['sft_loss'].update(sft_loss.detach())
                distill_loss = distill_loss + self.args.sft_alpha * sft_loss
            loss = loss + distill_loss * (num_distill / num_total)
        if num_text > 0:
            text_loss = cross_entropy_sum(logits[text_tokens], shifted_labels[text_tokens]) / num_text
            metrics['text_loss'].update(text_loss.detach())
            loss = loss + self.args.text_alpha * text_loss * (num_text / num_total)
        if not loss.requires_grad:
            loss = loss + logits.sum() * 0  # nothing to learn from this micro-batch; keep the graph
        return loss

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        model_inputs = inputs['model_inputs']
        gkd_batch: GKDBatch = inputs['gkd_batch']
        data_source = gkd_batch.data_source
        teacher_model_inputs = inputs['teacher_model_inputs']

        # logits_to_keep trims each forward to its completion region. student and teacher
        # are masked independently in the loss via their own labels (extract_active), so the
        # two sides can be trimmed independently even when OPSD makes their lengths differ.
        # Token masks of regular-text rows (None when the micro-batch has none). They are built on
        # the full sequences, so they must follow whatever trimming the labels get below.
        text_mask, teacher_text_mask = gkd_batch.text_token_mask, gkd_batch.teacher_text_token_mask
        has_text = text_mask is not None
        full_labels, full_teacher_labels = model_inputs['labels'], teacher_model_inputs['labels']

        use_logits_to_keep = self.get_use_logits_to_keep(self.template.sequence_parallel_size == 1)
        if use_logits_to_keep and not self.use_liger_gkd_loss:
            self.prepare_logits_to_keep(model_inputs)
            # Trim the teacher only when it runs a forward. Teacher API does not (top-k is
            # pre-assembled on the full sequence). For a local teacher forward, non-OPSD reuses
            # the student encoding (separate dict) and OPSD has its own encoding — both are trimmed
            # here so the teacher forward also benefits, while extract_active aligns each side via
            # its own labels.
            if not self.use_teacher_api:
                self.prepare_logits_to_keep(teacher_model_inputs)

        # Teacher labels come from the teacher-side encoding (== student encoding when non-OPSD).
        # Must be read AFTER prepare_logits_to_keep which may truncate labels.
        teacher_labels = teacher_model_inputs['labels']
        if has_text:
            text_mask = trim_token_mask(text_mask, full_labels, model_inputs)
            assert text_mask.shape == model_inputs['labels'].shape, (text_mask.shape, model_inputs['labels'].shape)
            if teacher_text_mask is not None:  # None when the teacher batch holds the distilled rows only
                teacher_text_mask = trim_token_mask(teacher_text_mask, full_teacher_labels, teacher_model_inputs)
                assert teacher_text_mask.shape == teacher_labels.shape, (teacher_text_mask.shape, teacher_labels.shape)

        # model_inputs is clean from template.encode; exclude 'labels' for model forward.
        forward_inputs = {k: v for k, v in model_inputs.items() if k != 'labels'}

        teacher_fwd_inputs = {k: v for k, v in teacher_model_inputs.items() if k != 'labels'}

        if self.use_liger_gkd_loss:
            unwrapped_student = self.accelerator.unwrap_model(model)
            # Non-OPSD batches share the student's tensors with the teacher side.
            same_inputs = teacher_model_inputs['input_ids'] is model_inputs['input_ids']
            if self._liger_same_input_teacher and same_inputs and not has_text and self._sp_size == 1:
                # A separate frozen teacher scoring the student's own inputs: the original fused path.
                loss = self._forward_redirection(
                    model, unwrapped_student,
                    lambda *_, **__: self._compute_liger_loss(unwrapped_student, model_inputs, forward_inputs),
                    **forward_inputs)
            else:
                loss = self._forward_redirection(
                    model, unwrapped_student, lambda *_, **__: self._compute_fused_loss(
                        model, unwrapped_student, model_inputs, forward_inputs, teacher_model_inputs,
                        teacher_fwd_inputs, text_mask, teacher_text_mask, data_source), **forward_inputs)
            outputs_student = None
        # Non-liger path: student forward + teacher output construction + JSD loss
        else:
            # With regular-text rows the cross-entropy terms are computed per row group from the
            # logits below; otherwise the model computes the SFT loss itself, as before.
            if self.args.sft_alpha > 0 and not has_text:
                forward_inputs['labels'] = model_inputs['labels']
            outputs_student = model(**forward_inputs)

            # Construct teacher_out — the only part that differs across modes
            def build_teacher_out() -> TeacherOutput:
                if self.use_teacher_api:
                    teacher_topk_logprobs = gkd_batch.teacher_topk_logprobs
                    teacher_topk_indices = gkd_batch.teacher_topk_indices
                    assert teacher_topk_logprobs is not None and teacher_topk_indices is not None, (
                        'teacher_topk_logprobs/teacher_topk_indices missing on gkd_batch; '
                        'ensure _prepare_inputs (or prediction_step) populated them.')
                    return TeacherOutput(
                        topk_logprobs=teacher_topk_logprobs,
                        topk_indices=teacher_topk_indices,
                        labels=teacher_labels,
                    )
                outputs_teacher = self._teacher_forward(model, teacher_fwd_inputs)
                return TeacherOutput(full_logits=outputs_teacher.logits, labels=teacher_labels)

            if has_text:
                # The teacher forward is skipped when every row of the micro-batch is regular text.
                loss = self._mixed_loss(outputs_student, build_teacher_out, model_inputs['labels'], teacher_labels,
                                        text_mask, teacher_text_mask, data_source)
            else:
                loss = self._compute_jsd_loss(outputs_student.logits, build_teacher_out(), model_inputs['labels'])
                metrics = self.custom_metrics['train' if self.model.training else 'eval']
                metrics['kd_loss'].update(loss.detach())
                if self.args.sft_alpha > 0 and data_source != DataSource.STUDENT:
                    metrics['sft_loss'].update(outputs_student.loss.detach())
                    loss = loss + self.args.sft_alpha * outputs_student.loss

        # Return loss
        if return_outputs:
            return (loss, outputs_student)
        else:
            return loss

    def _compute_liger_loss(self, unwrapped_student, model_inputs, forward_inputs):
        # Get base models (exclude lm_head to save memory)
        if is_peft_model(unwrapped_student):
            unwrapped_student = unwrapped_student.base_model.model
        base_student = getattr(unwrapped_student, getattr(unwrapped_student, 'base_model_prefix', 'model'),
                               unwrapped_student)

        unwrapped_teacher = self.accelerator.unwrap_model(self.teacher_model)
        base_teacher = getattr(unwrapped_teacher, getattr(unwrapped_teacher, 'base_model_prefix', 'model'),
                               unwrapped_teacher)

        # Forward through base models
        student_outputs = base_student(**forward_inputs, use_cache=False)

        load_context = self.load_teacher_model_context() if self.args.offload_teacher_model else nullcontext()
        with load_context:
            with torch.no_grad(), disable_gradient_checkpointing(self.teacher_model,
                                                                 self.args.gradient_checkpointing_kwargs):
                teacher_outputs = base_teacher(**forward_inputs, use_cache=False)

            # Get hidden states (shifted)
            student_hidden = student_outputs.last_hidden_state[:, :-1]
            teacher_hidden = teacher_outputs.last_hidden_state[:, :-1]

            # Release full outputs to free memory
            del student_outputs, teacher_outputs

            # Prepare labels (shifted)
            labels_mask = model_inputs['labels'] != -100
            masked_input_ids = torch.where(labels_mask, model_inputs['input_ids'],
                                           torch.full_like(model_inputs['input_ids'], -100))
            true_labels = masked_input_ids[:, 1:].contiguous()

            # Release intermediate tensors
            del labels_mask, masked_input_ids

            # Get output heads
            student_head = unwrapped_student.get_output_embeddings()
            teacher_head = unwrapped_teacher.get_output_embeddings()

            # The student head is an external parameter of the wrapped forward; ZeRO-3
            # manages its lifetime through backward. Only gather the teacher head here.
            teacher_context = get_gather_if_zero3_context(self, is_zero3=self.is_teacher_ds3)(teacher_head.weight)

            with teacher_context:
                # Compute liger fused JSD loss
                loss = self.liger_jsd_loss(
                    student_input=student_hidden,
                    student_weight=student_head.weight,
                    teacher_input=teacher_hidden,
                    teacher_weight=teacher_head.weight,
                    true_labels=true_labels,
                    student_bias=getattr(student_head, 'bias', None),
                    teacher_bias=getattr(teacher_head, 'bias', None),
                )
            # Release hidden states after loss computation
            del student_hidden, teacher_hidden, true_labels
        return loss

    @staticmethod
    def _base_and_head(unwrapped_model):
        """The backbone (everything below the LM head) and the output embedding of a model."""
        inner = unwrapped_model.base_model.model if is_peft_model(unwrapped_model) else unwrapped_model
        base = getattr(inner, getattr(inner, 'base_model_prefix', 'model'), inner)
        return base, inner.get_output_embeddings()

    def _teacher_hidden_and_head(self, model, teacher_fwd_inputs):
        """No-grad teacher final hidden states plus its LM head weight and bias, for the fused loss."""
        if self._is_self_distillation:
            unwrapped = self.accelerator.unwrap_model(model)
            base, head = self._base_and_head(unwrapped)
            adapter_ctx = unwrapped.disable_adapter() if self._teacher_use_disable_adapter else nullcontext()
            with torch.no_grad(), adapter_ctx, \
                    disable_gradient_checkpointing(model, self.args.gradient_checkpointing_kwargs):
                hidden = base(**teacher_fwd_inputs, use_cache=False).last_hidden_state
            bias = getattr(head, 'bias', None)
            return hidden, head.weight.detach(), None if bias is None else bias.detach()

        assert self.teacher_model is not None
        unwrapped_teacher = self.accelerator.unwrap_model(self.teacher_model)
        base, head = self._base_and_head(unwrapped_teacher)

        def hidden_and_head(*_, **__):
            # Read the head inside the forward: under FSDP2 its weight is only guaranteed unsharded here.
            hidden = base(**teacher_fwd_inputs, use_cache=False).last_hidden_state
            if self.is_fsdp_enabled:
                # FSDP2 groups the embedding and the LM head and marks that group's forward as
                # finished from a hook on the head module. The fused loss reads the head weight
                # instead of calling the module, so call it on one position: otherwise the group
                # stays "in forward" and can no longer be resharded for the EMA update.
                head(hidden[:, :1])
            weight, bias = head.weight.detach(), getattr(head, 'bias', None)
            if self.args.offload_teacher_model:
                weight = weight.clone()
            return hidden, weight, None if bias is None else bias.detach().clone()

        load_context = (self.load_teacher_model_context() if self.args.offload_teacher_model else nullcontext())
        autocast_ctx = nullcontext()
        if self._ema_autocast_dtype is not None:
            autocast_ctx = torch.autocast(device_type=self.accelerator.device.type, dtype=self._ema_autocast_dtype)
        with torch.no_grad(), load_context, autocast_ctx, disable_gradient_checkpointing(
                self.teacher_model, self.args.gradient_checkpointing_kwargs):
            hidden, weight, bias = self._forward_redirection(self.teacher_model, unwrapped_teacher, hidden_and_head,
                                                             **teacher_fwd_inputs)
        if weight.dtype != hidden.dtype:  # float32 EMA teacher scored at the student's precision
            weight = weight.to(hidden.dtype)
            bias = None if bias is None else bias.to(hidden.dtype)
        return hidden, weight, bias

    def _compute_fused_loss(self, model, unwrapped_student, model_inputs, forward_inputs, teacher_model_inputs,
                            teacher_fwd_inputs, text_mask, teacher_text_mask, data_source):
        """GKD loss from hidden states with Liger's chunked kernels; logits are never materialised.

        Same objective as the non-Liger path (see ``_mixed_loss``): JSD on distilled rows, plus
        ``sft_alpha`` cross-entropy on off-policy data, plus ``text_alpha`` cross-entropy on
        regular-text rows, normalised over all supervised tokens. The supervised positions of
        student and teacher are selected first, so the teacher may see a different context (OPSD).
        """
        base_student, student_head = self._base_and_head(unwrapped_student)
        student_bias = getattr(student_head, 'bias', None)
        sp_enabled = self._sp_size > 1
        metrics = self.custom_metrics['train' if self.model.training else 'eval']

        # Supervised positions, keyed by the token they predict. With sequence parallel these are
        # this rank's shard of the sequence, and the sequence-parallel state describes the student.
        if sp_enabled:
            shifted_labels, target_is_text = sp_local_targets(model_inputs, text_mask)
            student_sp_state = dict(sequence_parallel.extra_kwargs)
        else:
            shifted_labels = torch.roll(model_inputs['labels'], shifts=-1, dims=1)
            target_is_text = None if text_mask is None else torch.roll(text_mask, shifts=-1, dims=1)
        valid = shifted_labels != -100
        if target_is_text is not None:
            text_tokens, distill_tokens = valid & target_is_text, valid & ~target_is_text
        else:
            text_tokens, distill_tokens = None, valid
        num_distill = distill_tokens.sum()
        num_text = text_tokens.sum() if text_tokens is not None else num_distill.new_zeros(())
        any_distill = num_distill.clone()
        if sp_enabled:
            dist.all_reduce(any_distill, group=sequence_parallel.sp_group)

        # Teacher states for the distilled tokens held by this rank.
        teacher_states = teacher_weight = teacher_bias = None
        if any_distill > 0:
            if sp_enabled:
                teacher_labels, teacher_is_text = sp_local_targets(teacher_model_inputs, teacher_text_mask)
            else:
                teacher_labels = torch.roll(teacher_model_inputs['labels'], shifts=-1, dims=1)
                teacher_is_text = (None if teacher_text_mask is None else torch.roll(
                    teacher_text_mask, shifts=-1, dims=1))
            teacher_hidden, teacher_weight, teacher_bias = self._teacher_hidden_and_head(model, teacher_fwd_inputs)
            teacher_tokens = teacher_labels != -100
            if teacher_is_text is not None:
                teacher_tokens = teacher_tokens & ~teacher_is_text
            teacher_states = teacher_hidden[teacher_tokens]
            if sp_enabled:
                # The teacher sees a different (longer) sequence, so its shard boundaries fall
                # elsewhere: collect the supervised teacher states of the whole group in sequence
                # order and keep the stretch that lines up with this rank's student tokens.
                teacher_states = sp_gather_rows(teacher_states)
                assert teacher_states.shape[0] == any_distill, (
                    f'Label count mismatch: student={any_distill.item()}, teacher={teacher_states.shape[0]}. '
                    'Student and teacher must share the same response tokens.')
                offset = sp_rank_offset(num_distill)
                teacher_states = teacher_states[offset:offset + int(num_distill)]
                # Back to the student's sequence for its forward and backward.
                sequence_parallel.extra_kwargs.clear()
                sequence_parallel.extra_kwargs.update(student_sp_state)
            else:
                assert teacher_states.shape[0] == num_distill, (
                    f'Label count mismatch: student={num_distill.item()}, teacher={teacher_states.shape[0]}. '
                    'Student and teacher must share the same response tokens.')

        student_hidden = base_student(**forward_inputs, use_cache=False).last_hidden_state

        # Token sums of the terms on this rank (the kernels return means over their inputs).
        # Only the fused kernel's combined output carries a gradient: the soft / hard parts it
        # returns next to it are for reporting, and backpropagating through them yields zeros.
        zero = student_hidden.new_zeros((), dtype=torch.float32)
        distill_sum, kd_sum, sft_sum, text_sum = zero, zero, zero, zero
        use_sft = self.args.sft_alpha > 0 and data_source != DataSource.STUDENT
        if num_distill > 0:
            kwargs = dict(
                student_input=student_hidden[distill_tokens],
                student_weight=student_head.weight,
                teacher_input=teacher_states,
                teacher_weight=teacher_weight,
                true_labels=shifted_labels[distill_tokens],
                student_bias=student_bias,
                teacher_bias=teacher_bias)
            if use_sft:
                # distill_loss = kd + sft_alpha * sft, weighted inside the kernel
                distill_loss, kd_loss, sft_loss = self.liger_jsd_sft_loss(**kwargs)
                sft_sum = sft_loss.detach() * num_distill
            else:
                distill_loss = kd_loss = self.liger_jsd_loss(**kwargs)
            kd_sum = kd_loss.detach() * num_distill
            distill_sum = distill_loss * num_distill
        if num_text > 0:
            text_loss = self.liger_ce_loss(student_head.weight, student_hidden[text_tokens],
                                           shifted_labels[text_tokens], student_bias)
            text_sum = text_loss * num_text
        local_sum = distill_sum + self.args.text_alpha * text_sum
        if not local_sum.requires_grad:
            local_sum = local_sum + student_hidden.sum() * 0  # nothing to learn on this rank; keep the graph

        stats = torch.stack([s.detach().float() for s in (local_sum, kd_sum, sft_sum, text_sum, num_distill, num_text)])
        if sp_enabled:
            dist.all_reduce(stats, group=sequence_parallel.sp_group)
        total, kd_total, sft_total, text_total, total_distill, total_text = stats.unbind()
        num_total = (total_distill + total_text).clamp(min=1)
        if total_distill > 0:
            metrics['kd_loss'].update(kd_total / total_distill)
            if use_sft:
                metrics['sft_loss'].update(sft_total / total_distill)
        if total_text > 0:
            metrics['text_loss'].update(text_total / total_text)

        if not sp_enabled:
            return local_sum / num_total
        # Every rank reports the loss of the whole sequence. Its gradient flows through this rank's
        # tokens only and is scaled by the group size, as `GatherLoss` does for the SFT loss, because
        # the gradients of the group's ranks are averaged rather than summed.
        local_loss = local_sum * (self._sp_size / num_total)
        return local_loss + (total / num_total - local_loss).detach()

    def _log_student_completions(self, generated_samples) -> None:
        """Log student completions from generated GKDSample list."""
        if not self.log_completions:
            return
        messages = [s.messages[:-1] for s in generated_samples]
        completions = [deepcopy(s.messages[-1]['content']) for s in generated_samples]
        valid_messages = gather_object(messages)
        valid_completions = gather_object(completions)
        self._logs['prompt'].extend(self._apply_chat_template_to_messages_list(valid_messages))
        self._logs['completion'].extend(valid_completions)

    def _encode_samples(self, samples: List[GKDSample]):
        """Encode student + teacher (OPSD-aware). Mirrors Megatron GKD _encode_samples.

        Args:
            samples: Samples to encode (may be generated samples for STUDENT mode).

        Returns:
            (encoded_inputs, teacher_encoded_or_None) — ``teacher_encoded`` is non-None
            only for OPSD; non-OPSD returns None (teacher reuses the student encoding).
        """
        template = self.template

        with self._template_context(template):
            student_encoded_list, teacher_encoded_list, has_opsd = encode_gkd_samples(samples, template)
            encoded_inputs = to_device(template.data_collator(student_encoded_list), self.accelerator.device)
        if has_opsd:
            with self._template_context(template):
                teacher_encoded = to_device(template.data_collator(teacher_encoded_list), self.accelerator.device)
        else:
            teacher_encoded = None

        return encoded_inputs, teacher_encoded

    def _build_teacher_requests(self, samples: List[GKDSample]):
        """Build teacher API requests from samples (mirrors Megatron GKD)."""
        return build_teacher_requests(samples, self.template)

    def _rollout_samples(self, inputs: DataType) -> List[GKDSample]:
        """Pick the data source, convert rows to samples, and generate for the STUDENT branch."""
        if self._get_random_num() <= self.lmbda:
            self._data_source = DataSource.STUDENT
        else:
            self._data_source = DataSource.DATASET

        on_policy = self._data_source == DataSource.STUDENT
        if inputs and isinstance(inputs[0], dict) and PACKED_ROWS_KEY in inputs[0]:
            # `--packing`: each item is a pack of rows sized to the token budget. The rows were
            # already measured (and over-long ones dropped) when the packs were built.
            rank = self.accelerator.process_index
            inputs = [{
                **row, PACK_ID_KEY: f'{rank}:{k}'
            } for k, item in enumerate(inputs) for row in item[PACKED_ROWS_KEY]]
        elif self.template.truncation_strategy == 'raise':
            # Regular-text rows are always trained on their own response, so it is kept for them
            # even on on-policy steps. Evaluated per row because resampling may swap rows.
            # Rows of a cached dataset are already tokenized and are passed through untouched.
            strip_response = (lambda row: not is_text_row(row.get('distill'))) if on_policy else False
            raw_idx = [i for i, row in enumerate(inputs) if not (isinstance(row, dict) and is_pre_encoded(row))]
            if raw_idx:
                checked = self.resample_encode_failed_inputs([inputs[i] for i in raw_idx],
                                                             strip_response=strip_response)
                inputs = list(inputs)
                for i, row in zip(raw_idx, checked):
                    inputs[i] = row
        samples = self.to_samples(inputs)

        if on_policy:
            # Only distilled rows are rolled out; regular-text rows stay teacher-forced.
            rollout_idx = [i for i, sample in enumerate(samples) if not sample.is_text_row]
            if rollout_idx:
                # Generation at full-batch level (uses _generate_completions from mixin)
                generated = self._generate_completions([samples[i] for i in rollout_idx])
                assert len(generated) == len(rollout_idx), (len(generated), len(rollout_idx))
                for i, sample in zip(rollout_idx, generated):
                    samples[i] = sample
                self._log_student_completions(generated)
        return samples

    def split_by_mini_batches(self, samples: List[GKDSample]) -> List[List[GKDSample]]:
        """With `--packing`, every pack is one micro-batch; otherwise rows are split evenly as usual."""
        if not samples or not self.model.training or samples[0].extra.get(PACK_ID_KEY) is None:
            return super().split_by_mini_batches(samples)
        if self._sp_size > 1:
            # Every rank of the group brings its own packs; all of them work through the same list.
            gathered = [None] * sequence_parallel.sp_world_size
            dist.all_gather_object(gathered, samples, group=sequence_parallel.sp_group)
            samples = [sample for rank_samples in gathered for sample in rank_samples]
        chunks, last = [], None
        for sample in samples:
            pack = sample.extra[PACK_ID_KEY]
            if pack != last:
                chunks.append([])
                last = pack
            chunks[-1].append(sample)
        return chunks

    def _score_completions(self, samples: List[GKDSample]) -> List[GKDSample]:
        """GKD has no reward scoring; teacher signals are filled in ``_postprocess_batch``."""
        return samples

    @profiling_decorator
    def _prepare_batch_inputs(self, samples: List[GKDSample]) -> List[Dict[str, Any]]:
        """Encode + collate samples into per-micro-batch ``{model_inputs, gkd_batch}`` dicts.

        Mirrors GRPO ``_prepare_batch_inputs``: takes all samples and splits internally.
        """
        sample_chunks = self.split_by_mini_batches(samples)
        ga_batch_encoded_inputs: List[Dict[str, Any]] = []
        for chunk_samples in sample_chunks:
            encoded_inputs, teacher_encoded = self._encode_samples(chunk_samples)
            # teacher_encoded is non-None only for OPSD. Non-OPSD reuses the student encoding
            # for the teacher, but as a separate dict so each side can run prepare_logits_to_keep
            # independently without aliasing.
            teacher_model_inputs = teacher_encoded or dict(encoded_inputs)
            gkd_batch = GKDBatch(data_source=self._data_source)
            text_rows = [sample.is_text_row for sample in chunk_samples]
            if any(text_rows):
                gkd_batch.text_token_mask = row_token_mask(encoded_inputs, text_rows)
                distill_samples = [sample for sample in chunk_samples if not sample.is_text_row]
                if distill_samples and not self.use_teacher_api:
                    # A local teacher never scores regular-text rows, so they are left out of its
                    # batch: its forward then costs only the distilled rows.
                    distill_encoded, distill_teacher_encoded = self._encode_samples(distill_samples)
                    teacher_model_inputs = distill_teacher_encoded or distill_encoded
                else:
                    gkd_batch.teacher_text_token_mask = row_token_mask(teacher_model_inputs, text_rows)
            result: Dict[str, Any] = {
                'model_inputs': encoded_inputs,
                'gkd_batch': gkd_batch,
                'teacher_model_inputs': teacher_model_inputs,
            }
            if self.use_teacher_api:
                result['_teacher_requests'] = self._build_teacher_requests(chunk_samples)
                result['_chunk_samples'] = chunk_samples
            ga_batch_encoded_inputs.append(result)
        return ga_batch_encoded_inputs

    def _postprocess_batch(self, samples: List[GKDSample], batch_encoded_inputs: List[Dict[str, Any]]) -> None:
        """Fetch teacher logprobs via API and fill them into each ``gkd_batch``."""
        if self.use_teacher_api:
            self._fetch_and_assemble_teacher_logprobs(batch_encoded_inputs)

    def _log_rollout(self, samples: List[GKDSample]) -> None:
        """Student completions are logged in ``_rollout_samples``; nothing extra here."""

    @profiling_decorator
    def _prepare_inputs(self, inputs: DataType) -> Dict[str, torch.Tensor]:
        mode = 'train' if self.model.training else 'eval'
        steps_per_generation = self.args.steps_per_generation * self._sp_size
        if mode == 'train':
            if self._step % steps_per_generation == 0 or self._buffered_inputs is None:
                self._buffered_inputs = self._generate_and_score_completions(inputs)
            inputs = self._buffered_inputs[self._step % steps_per_generation]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(inputs)[0]
        return inputs

    def _fetch_and_assemble_teacher_logprobs(self, chunks):
        """Fetch teacher logprobs via API using sample-based _teacher_requests.

        Each sample routes to exactly one teacher by tag (single teacher = all samples). Routing
        runs once over the flattened chunks, so a single teacher is one DP gather → infer → slice.
        The parsed results are sliced back per chunk and fed to ``assemble_teacher_output``.
        """
        flat_samples, flat_requests, chunk_sizes = [], [], []
        for c in chunks:
            reqs = c.pop('_teacher_requests', [])
            flat_samples.extend(c.pop('_chunk_samples', []))
            flat_requests.extend(reqs)
            chunk_sizes.append(len(reqs))

        parsed = fetch_teacher_parsed_by_routing(
            flat_samples,
            flat_requests,
            self.teacher_configs,
            self.teacher_clients,
            gather_fn=self._gather_teacher_requests,
            infer_fn=lambda handle, client: self._infer_teacher_requests(
                handle, topk=self.gkd_logits_topk, teacher_client=client),
            scatter_fn=self._scatter_teacher_parsed,
            is_main_process=self.accelerator.is_main_process,
            tag_key=self.args.teacher_tag_key)

        per_chunk_parsed, offset = [], 0
        for cs in chunk_sizes:
            per_chunk_parsed.append(parsed[offset:offset + cs])
            offset += cs

        for c, chunk_parsed in zip(chunks, per_chunk_parsed):
            gkd_batch: GKDBatch = c['gkd_batch']
            target = c['teacher_model_inputs']
            teacher_out = assemble_teacher_output(
                chunk_parsed,
                teacher_model_inputs=target,
                topk=self.gkd_logits_topk,
                template_padding_free=self.template.padding_free,
                device=target['input_ids'].device,
            )
            gkd_batch.teacher_topk_logprobs = teacher_out.topk_logprobs
            gkd_batch.teacher_topk_indices = teacher_out.topk_indices

    @profiling_decorator
    def training_step(self,
                      model: nn.Module,
                      inputs: DataType,
                      num_items_in_batch: Optional[int] = None) -> torch.Tensor:
        return HFSFTTrainer.training_step(self, model, inputs, num_items_in_batch)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    @contextmanager
    def offload_context(self):
        """Offload student model and optimizer to CPU during vLLM on-policy generation."""
        if self.args.offload_model:
            self.offload_model(self.accelerator.unwrap_model(self.model))
        if getattr(self, 'optimizer', None) and self.args.offload_optimizer:
            self.offload_optimizer()

        try:
            yield
        finally:
            if self.args.offload_model:
                self.load_model(self.accelerator.unwrap_model(self.model))
            if getattr(self, 'optimizer', None) and self.args.offload_optimizer:
                self.load_optimizer()

    def _get_random_num(self) -> float:
        """
        Generate a deterministic random number.

        Uses an isolated Random instance to avoid interfering with the global
        random state, ensuring thread-safety and consistent behavior across processes.

        Returns:
            float: A random number in the range [0.0, 1.0).
        """
        seed = int(getattr(self.args, 'seed', 0))
        seed += int(self.state.global_step)
        rng = random.Random(seed)
        return rng.random()

    def _prepare_liger_loss(self):
        """Initialize liger loss if enabled."""
        args = self.args
        self.use_liger_gkd_loss = False
        self._liger_same_input_teacher = False
        if getattr(args, 'use_liger_kernel', False):
            if self.use_teacher_api:
                raise ValueError('Liger GKD loss needs teacher hidden states; the teacher API is not supported.')
            if not _liger_kernel_available:
                raise ImportError(
                    'Liger kernel is not installed. Please install liger-kernel by running: pip install liger-kernel')
            assert self.gkd_logits_topk is None, 'Top-k mode is not supported with liger loss'
            jsd_kwargs = dict(beta=self.beta, ignore_index=-100, temperature=self.temperature, compiled=False)
            self.liger_jsd_loss = LigerFusedLinearJSDLoss(weight_hard_loss=0.0, weight_soft_loss=1.0, **jsd_kwargs)
            # Fused JSD + sft_alpha * CE for off-policy data, and fused CE for regular-text rows.
            self.liger_jsd_sft_loss = LigerFusedLinearJSDLoss(
                weight_hard_loss=args.sft_alpha, weight_soft_loss=1.0, return_soft_hard_loss=True, **jsd_kwargs)
            self.liger_ce_loss = LigerFusedLinearCrossEntropyLoss(reduction='mean')
            self._forward_redirection = _ForwardRedirection()
            self.use_liger_gkd_loss = True
            # The configuration the original fused path covers; everything else (self-distillation,
            # EMA teacher, OPSD views, SFT mixing, regular-text rows) goes through _compute_fused_loss.
            self._liger_same_input_teacher = (
                self.teacher_model is not None and self.teacher_ema_decay is None and args.sft_alpha == 0)

    def _prepare_logging(self):
        """Initialize logging components for on-policy rollout tracking."""
        args = self.args
        self.log_completions = args.log_completions
        self.wandb_log_unique_prompts = getattr(args, 'wandb_log_unique_prompts', False)
        self.jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'completions.jsonl'))

        # Initialize logs deque for storing rollout data (aligned with GRPO)
        self._logs = {
            'prompt': deque(),
            'completion': deque(),
        }

    def _apply_chat_template_to_messages_list(self, messages_list: DataType):
        """Convert messages list to prompt text list using template (aligned with GRPO)."""
        prompts_text = []
        for messages in messages_list:
            remove_response(messages)
            template_inputs = TemplateInputs.from_dict({'messages': messages})
            res = self.template.encode(template_inputs)
            prompts_text.append(self.template.safe_decode(res['input_ids']))
        return prompts_text

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        """Override log method to include completion table logging (aligned with GRPO)."""
        # Call parent log method
        import transformers
        from packaging import version
        if version.parse(transformers.__version__) >= version.parse('4.47.0.dev0'):
            super().log(logs, start_time)
        else:
            super().log(logs)

        # Log completions table if we have data (only for on-policy generations)
        if self.accelerator.is_main_process and self.log_completions and len(self._logs['prompt']) > 0:
            seen_nums = len(self._logs['prompt'])
            table = {
                'step': [str(self.state.global_step)] * seen_nums,
                'prompt': list(self._logs['prompt'])[:seen_nums],
                'completion': list(self._logs['completion'])[:seen_nums],
            }

            # Write to jsonl
            self.jsonl_writer.append(table)

            self._logs['prompt'].clear()
            self._logs['completion'].clear()
            # Log to wandb if enabled
            report_to_wandb = self.args.report_to and 'wandb' in self.args.report_to and wandb.run is not None
            if report_to_wandb:
                wandb_table = table.copy()
                import pandas as pd
                df = pd.DataFrame(wandb_table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=['prompt'])
                wandb.log({'completions': wandb.Table(dataframe=df)})

            # Log to swanlab if enabled
            report_to_swanlab = self.args.report_to and 'swanlab' in self.args.report_to and swanlab_get_run(
            ) is not None
            if report_to_swanlab:
                headers = list(table.keys())
                rows = []
                for i in range(len(table['step'])):
                    row = [table[header][i] for header in headers]
                    rows.append(row)
                swanlab.log({'completions': swanlab.echarts.Table().add(headers, rows)})
