# Copyright (c) ModelScope Contributors. All rights reserved.
"""Token-budget packing for GKD rows.

SFT packs an already tokenized dataset. GKD keeps its rows raw, because on-policy steps need the
messages to generate from, and a distilled row is encoded twice: once as the student sees it and
once as the teacher sees it. Packing therefore works on the two lengths of every row and keeps
both the student sequence and the teacher sequence of a pack within the budget.

Rows of a cached dataset (``--cached_dataset``) are already tokenized. They carry no messages, so
they can only be trained with cross-entropy on their own tokens: they are regular-text rows.
"""
from torch.utils.data import Dataset
from typing import Any, Dict, List, Optional, Sequence, Tuple

from swift.utils import get_logger

logger = get_logger()

PACKED_ROWS_KEY = 'packed_rows'
PACK_ID_KEY = '_pack'


def is_pre_encoded(row: Dict[str, Any]) -> bool:
    """Whether a row comes from a cached (tokenized) dataset: token ids but no messages."""
    return row.get('input_ids') is not None and not row.get('messages')


def row_lengths(row: Dict[str, Any], template, generation_reserve: int = 0) -> Tuple[int, int]:
    """Token lengths of a row in the student sequence and in the teacher sequence.

    The teacher length is 0 for rows the teacher never scores (regular-text rows).

    Which steps are on-policy is decided during training, per optimizer step, so a pack must fit
    either way. With ``generation_reserve`` (the maximum number of sampled tokens) a distilled row
    therefore counts as its prompt plus the longer of its dataset response and the reserve, in
    both sequences. Returns ``(-1, -1)`` if the row cannot be encoded (for example when it exceeds
    ``max_length``).
    """
    if is_pre_encoded(row):
        length = row.get('length')
        return (int(length) if length is not None else len(row['input_ids'])), 0
    from swift.rl_core.data import GKDSample
    from .gkd_helpers import encode_teacher_view
    from .utils import encode_sample
    try:
        sample = GKDSample.from_row(row)
        student = len(encode_sample(sample, template)['input_ids'])
        if sample.is_text_row:
            return student, 0
        teacher = len(encode_teacher_view(sample, template)['input_ids']) if sample.build_teacher_view() else student
        extra = 0
        if generation_reserve > 0:
            prompt = len(encode_sample(sample, template, encode_prompt_only=True)['input_ids'])
            extra = max(0, generation_reserve - (student - prompt))
        return student + extra, teacher + extra
    except Exception:
        return -1, -1


def pack_indices(lengths: Sequence[Tuple[int, int]],
                 budget: int,
                 open_packs: int = 64) -> Tuple[List[List[int]], List[int]]:
    """First-fit-decreasing packing under two budgets.

    Args:
        lengths: ``(student_length, teacher_length)`` per row; negative marks an unusable row.
        budget: maximum total student length and maximum total teacher length of a pack.
        open_packs: how many of the most recently opened packs a row is tried against.

    Returns:
        ``(packs, dropped)``: row indices per pack, and the indices that fit no pack on their own.
    """
    order = sorted(range(len(lengths)), key=lambda i: -max(lengths[i]))
    packs: List[List[int]] = []
    used: List[List[int]] = []
    dropped: List[int] = []
    for i in order:
        student, teacher = lengths[i]
        if student < 0 or student > budget or teacher > budget:
            dropped.append(i)
            continue
        for k in range(max(0, len(packs) - open_packs), len(packs)):
            if used[k][0] + student <= budget and used[k][1] + teacher <= budget:
                packs[k].append(i)
                used[k][0] += student
                used[k][1] += teacher
                break
        else:
            packs.append([i])
            used.append([student, teacher])
    return packs, dropped


def _known_lengths(dataset) -> List[Optional[Tuple[int, int]]]:
    """Lengths that are already stored with the rows, so those rows need no tokenization.

    - Rows of a cached dataset (``swift export --to_cached_dataset``) carry ``lengths``. That is
      the student length; it is all that is needed for regular-text rows, which the teacher skips.
    - Tokenized rows (token ids, no messages) carry ``length``.
    """
    from swift.rl_core.data import is_text_row
    columns = getattr(dataset, 'column_names', None) or []
    known: List[Optional[Tuple[int, int]]] = [None] * len(dataset)
    if 'lengths' in columns and 'distill' in columns:
        for i, (lengths, distill) in enumerate(zip(dataset['lengths'], dataset['distill'])):
            if lengths and is_text_row(distill):
                known[i] = (int(max(lengths)), 0)
    if 'length' in columns and 'input_ids' in columns:
        if 'messages' in columns:
            has_messages = [messages is not None for messages in dataset['messages']]
        else:
            has_messages = [False] * len(dataset)
        for i, (length, messages) in enumerate(zip(dataset['length'], has_messages)):
            if length is not None and not messages:
                known[i] = (int(length), 0)
    return known


def compute_lengths(dataset,
                    template,
                    generation_reserve: int = 0,
                    num_proc: int = 1,
                    load_from_cache_file: bool = True) -> List[Tuple[int, int]]:
    """``row_lengths`` for every row; tokenizes only the rows whose length is not already stored."""
    lengths = _known_lengths(dataset)
    todo = [i for i, length in enumerate(lengths) if length is None]
    logger.info(f'GKD packing: {len(lengths) - len(todo)} row lengths read from the dataset, '
                f'{len(todo)} rows to tokenize.')
    if todo:

        def measure(row):
            student, teacher = row_lengths(row, template, generation_reserve)
            return {'_student_length': student, '_teacher_length': teacher}

        subset = dataset.select(todo) if len(todo) < len(dataset) else dataset
        measured = subset.map(
            measure,
            num_proc=num_proc if num_proc > 1 else None,
            remove_columns=subset.column_names,
            load_from_cache_file=load_from_cache_file,
            desc='GKD packing: measuring rows')
        for i, student, teacher in zip(todo, measured['_student_length'], measured['_teacher_length']):
            lengths[i] = (student, teacher)
    return lengths


class GKDPackingDataset(Dataset):
    """Dataset whose items are packs: ``{'packed_rows': [row, ...]}`` within a token budget."""

    def __init__(self, dataset, packs: List[List[int]]):
        self.dataset = dataset
        self.packs = packs

    @classmethod
    def from_dataset(cls,
                     dataset,
                     template,
                     packing_length: int,
                     generation_reserve: int = 0,
                     num_proc: int = 1,
                     load_from_cache_file: bool = True) -> 'GKDPackingDataset':
        lengths = compute_lengths(dataset, template, generation_reserve, num_proc, load_from_cache_file)
        packs, dropped = pack_indices(lengths, packing_length)
        student_tokens = sum(lengths[i][0] for pack in packs for i in pack)
        teacher_tokens = sum(lengths[i][1] for pack in packs for i in pack)
        logger.info(f'GKD packing: {len(dataset) - len(dropped)} rows in {len(packs)} packs of up to '
                    f'{packing_length} tokens; student sequences are {student_tokens / max(1, len(packs)):.0f} '
                    f'tokens on average ({100 * student_tokens / max(1, len(packs) * packing_length):.1f}% of the '
                    f'budget), teacher sequences {teacher_tokens / max(1, len(packs)):.0f}.')
        if dropped:
            logger.warning(f'GKD packing: dropped {len(dropped)} rows that could not be encoded or exceed '
                           f'{packing_length} tokens on their own.')
        return cls(dataset, packs)

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {PACKED_ROWS_KEY: [self.dataset[i] for i in self.packs[index]]}
