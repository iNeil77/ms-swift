# Copyright (c) ModelScope Contributors. All rights reserved.
"""The in-process rollout engine with a bounded, evicting KV cache.

It takes the place of :class:`~swift.infer_engine.TransformersEngine` when an eviction policy is set. Each
response choice carries the sampling log-probs and the eviction record of its sequence.
"""
import torch
from typing import Any, Dict, List, Optional

from swift.infer_engine.protocol import ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage, RequestConfig
from swift.infer_engine.transformers_engine import TransformersEngine
from swift.infer_engine.utils import AdapterRequest
from swift.utils import get_logger
from .config import EvictionConfig
from .generator import EvictingGenerator

logger = get_logger()


class EvictingTransformersEngine(TransformersEngine):
    """Generates through an :class:`~swift.kv_evict.cache.EvictingCache`.

    Args:
        eviction_config: Cache and policy parameters.
        share_prompt_prefill: Read identical prompts once and copy the cache state to their rows.
        record_source: ``rollout`` attaches the eviction times of the sampling pass. ``trainer_chunked``
            re-reads each sampled sequence in chunks without gradient and attaches the times of that pass,
            which is what keys_values trains through; the sampling log-probs are kept either way.
        allow_truncated_sampling: Accept ``top_k`` / ``top_p``. The recorded log-probs are those of the full
            softmax, so with truncation they are not the log-probs of the sampling distribution. For
            evaluation only.
    """

    def __init__(self,
                 model,
                 *,
                 eviction_config: EvictionConfig,
                 share_prompt_prefill: bool = True,
                 record_source: str = 'rollout',
                 allow_truncated_sampling: bool = False,
                 **kwargs):
        super().__init__(model, **kwargs)
        if record_source not in ('rollout', 'trainer_chunked'):
            raise ValueError(f"eviction_record_source must be 'rollout' or 'trainer_chunked', got {record_source!r}")
        self.eviction_config = eviction_config
        self.share_prompt_prefill = share_prompt_prefill
        self.record_source = record_source
        self.allow_truncated_sampling = allow_truncated_sampling
        self.return_records = True
        self.generator = EvictingGenerator(self.model, eviction_config)

    def _stop_fn(self, stop_words: List[str]):
        if not stop_words:
            return None
        tokenizer = self.tokenizer

        def stop(tokens: List[int]) -> bool:
            # As `StopWordsCriteria`: stop words span at most the last 20 tokens.
            text = tokenizer.decode(tokens[-20:])
            return any(word in text for word in stop_words)

        return stop

    def _infer_full(self, inputs: Dict[str, Any], *, generation_config, adapter_request: Optional[AdapterRequest],
                    request_config: RequestConfig, template_inputs) -> List[ChatCompletionResponse]:
        if adapter_request is not None:
            raise NotImplementedError('The evicting engine does not switch adapters per request')
        if 'input_ids' not in inputs:
            raise NotImplementedError('The evicting engine needs token inputs (text-only models)')
        if (request_config.n or 1) != 1 or (generation_config.num_beams or 1) != 1:
            raise NotImplementedError('The evicting engine generates one sampled sequence per request')
        penalty = generation_config.repetition_penalty
        if penalty not in (None, 1.0):
            raise ValueError('repetition_penalty changes the sampling distribution, which the trainer does not '
                             'model; it must be 1.0 with an evicting cache')
        do_sample = bool(generation_config.do_sample)
        temperature = generation_config.temperature if do_sample else 0.0
        # Truncation comes from the request only. `prepare_generation_config` fills an unset top_k / top_p from
        # the model's own generation config (top_k=20 for Qwen3), which would silently truncate the sampling
        # distribution of a request that turned them off.
        top_k = request_config.top_k if do_sample and (request_config.top_k or 0) > 0 else None
        top_p = request_config.top_p if do_sample and request_config.top_p is not None else None
        if (request_config.min_p or 0.0) > 0:
            raise ValueError('min_p truncates the sampling distribution; it must be 0 with an evicting cache')
        truncated = bool(top_k) or (top_p is not None and top_p < 1.0)
        if truncated and not self.allow_truncated_sampling:
            raise ValueError(
                f'top_k={top_k} / top_p={top_p} truncate the sampling distribution. The trainer models the full '
                'softmax, so rollouts for training must run with top_k and top_p off (--top_k -1 --top_p 1).')

        input_ids = inputs['input_ids']
        attention_mask = inputs.get('attention_mask')
        prompts = []
        for i in range(input_ids.shape[0]):
            row = input_ids[i] if attention_mask is None else input_ids[i][attention_mask[i].bool()]
            prompts.append(row.tolist())

        eos = generation_config.eos_token_id
        eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
        generator = None
        if request_config.seed is not None:
            generator = torch.Generator(device=self.generator.device).manual_seed(int(request_config.seed))
        results = self.generator.generate(
            prompts,
            max_new_tokens=generation_config.max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_ids=eos,
            stop_fn=self._stop_fn(getattr(generation_config, 'stop_words', None) or []),
            generator=generator,
            share_prompt_prefill=self.share_prompt_prefill,
            record=self.return_records and self.record_source == 'rollout')

        responses = []
        for i, result in enumerate(results):
            record = result.record
            if self.return_records and self.record_source == 'trainer_chunked':
                _, record = self.generator.reread(
                    result.prompt_ids + result.token_ids, len(result.prompt_ids), temperature=temperature)
            token_ids = result.token_ids
            logprobs = None
            if request_config.logprobs:
                tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
                logprobs = {
                    'content': [{
                        'token': token,
                        'logprob': logprob,
                        'bytes': None,
                        'top_logprobs': None
                    } for token, logprob in zip(tokens, result.logprobs)]
                }
            text = self.template.decode_generate_ids(token_ids, template_inputs=template_inputs[i])
            choice = ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(
                    role='assistant',
                    content=text,
                    tool_calls=self._get_toolcall(text, template_inputs=template_inputs[i])),
                finish_reason=result.finish_reason,
                logprobs=logprobs,
                token_ids=token_ids if request_config.return_details else None,
                eviction_record=record)
            responses.append(
                ChatCompletionResponse(
                    model=self.model_name,
                    choices=[choice],
                    usage=self._get_usage_info(len(result.prompt_ids), len(token_ids)),
                    prompt_token_ids=result.prompt_ids if request_config.return_details else None))
        return responses
