"""Offline GRPO batch collation to the layout ``OfflineGRPOTrainer.compute_loss`` expects."""

from dataclasses import dataclass
from typing import Any

import torch
from trl.trainer.utils import pad

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

# Raw reference scores align with completion tokens, independent of the scoring parallelism.
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"
# The packed layout's keys (:class:`OfflineGRPOPackedDataCollator`): integer tensors derived from the rows, beside them.
PACKED_TOKENS_KEY = "packed_tokens"
PACKED_POSITIONS_KEY = "packed_positions"
PACKED_CU_SEQ_LENS_KEY = "packed_cu_seq_lens"
PACKED_MAX_LENGTH_KEY = "packed_max_length"
PACKED_ROW_TOKENS_KEY = "packed_row_tokens"
PACKED_SLOT_INDEX_KEY = "packed_slot_index"
PACKED_SLOT_TARGETS_KEY = "packed_slot_targets"
PACKED_SLOT_ROWS_KEY = "packed_slot_rows"
PACKED_SLOT_COLUMNS_KEY = "packed_slot_columns"
PACKED_SLOT_LIVE_KEY = "packed_slot_live"
# Below this a packed row's length rounds up to a multiple of it; above, to an eighth of its power of two.
PACKED_BUCKET_FLOOR = 64


def _group_tensors(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        column: torch.tensor([row[column] for row in features]) for column in ("group_id", "group_size", "advantage")
    }


def _has_reference_rows(features: list[dict[str, Any]]) -> bool:
    """Both layouts require references to match the same raw completion tokens."""
    if not features:
        raise ValueError("Offline GRPO needs at least one row per batch")
    has_reference = REF_PER_TOKEN_LOGPS_COLUMN in features[0]
    for row in features:
        if (REF_PER_TOKEN_LOGPS_COLUMN in row) != has_reference:
            raise ValueError("Offline GRPO cannot mix rows with and without reference log-probs")
        if has_reference:
            values, tokens = row[REF_PER_TOKEN_LOGPS_COLUMN], row["completion_input_ids"]
            if len(values) != len(tokens):
                raise ValueError(
                    f"{REF_PER_TOKEN_LOGPS_COLUMN} holds {len(values)} values for a completion of "
                    f"{len(tokens)} tokens; the raw reference must match tokenization: scores must be "
                    "one per completion token under the run's own length caps."
                )
    return has_reference


@dataclass
class OfflineGRPODataCollatorWithPadding:
    """Pads to the batch's max length, prompts left-padded."""

    pad_token_id: int = 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_input_ids = []
        completion_input_ids = []
        substituted_completion: list[bool] = []
        ref_logps: list[torch.Tensor] = []
        has_ref_logps = _has_reference_rows(features)

        for example in features:
            # Never empty: the trainer's tokenize map refuses a prompt with no tokens.
            prompt_input_ids.append(torch.tensor(example["prompt_input_ids"], dtype=torch.long))

            comp_ids = example["completion_input_ids"]
            substituted_completion.append(not comp_ids)
            if has_ref_logps:
                values = example[REF_PER_TOKEN_LOGPS_COLUMN]
                ref_logps.append(torch.tensor(values or [0.0], dtype=torch.float32))
            if not comp_ids:
                if is_global_main_process():
                    logger.warning("Empty completion_input_ids found, using pad token")
                comp_ids = [self.pad_token_id]
            completion_input_ids.append(torch.tensor(comp_ids, dtype=torch.long))

        prompt_attention_mask = [torch.ones_like(input_ids) for input_ids in prompt_input_ids]
        # A substituted row is masked out: the pad token stands in for a completion the policy never
        # produced, so training it would reinforce that token at this row's advantage.
        completion_attention_mask = [
            torch.zeros_like(input_ids) if substituted else torch.ones_like(input_ids)
            for input_ids, substituted in zip(completion_input_ids, substituted_completion, strict=True)
        ]

        output = {
            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad(prompt_attention_mask, padding_value=0, padding_side="left"),
            "completion_input_ids": pad(completion_input_ids, padding_value=self.pad_token_id),
            "completion_attention_mask": pad(completion_attention_mask, padding_value=0),
            **_group_tensors(features),
        }
        if has_ref_logps:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = pad(ref_logps, padding_value=0)

        return output


def packed_token_bucket(tokens: int) -> int:
    """The packed row width ``tokens`` rounds up to: a multiple of :data:`PACKED_BUCKET_FLOOR`, coarsening above 1,024
    tokens to an eighth of the power of two below, so a run sees a few dozen widths and a long row wastes under 13%."""
    step = max(PACKED_BUCKET_FLOOR, 1 << max((tokens - 1).bit_length() - 4, 0))
    return -(-tokens // step) * step


def build_packed_layout(features: list[dict[str, Any]], pad_token_id: int, *, bucketed: bool) -> dict[str, Any]:
    """Each row's prompt and completion as one document of a ``[1, N]`` row, positions restarting per document, then a
    padding document of at least one token (to :func:`packed_token_bucket` when ``bucketed``). One scored slot per
    position: a row scores ``max(completion tokens, 1)`` positions, the hidden state before each target, and the
    slots past them point at the padding document with ``live`` 0. ``N`` slots in all, so the shapes follow ``N``."""
    documents, slot_index, targets, slot_rows, slot_columns, slot_live, row_tokens = [], [], [], [], [], [], []
    start = 0
    for row, example in enumerate(features):
        prompt, completion = list(example["prompt_input_ids"]), list(example["completion_input_ids"])
        live = 1 if completion else 0
        completion = completion or [pad_token_id]
        documents.append(prompt + completion)
        width = len(completion)
        end = start + len(prompt) + width
        slot_index += range(end - 1 - width, end - 1)
        targets += completion
        slot_rows += [row] * width
        slot_columns += range(width)
        slot_live += [live] * width
        row_tokens.append(width * live)
        start = end
    real = start
    total = packed_token_bucket(real + 1) if bucketed else real + 1
    documents.append([pad_token_id] * (total - real))
    spare = total - len(slot_index)
    ends = torch.tensor([len(document) for document in documents]).cumsum(0)
    return {
        PACKED_TOKENS_KEY: torch.tensor([token for document in documents for token in document]).unsqueeze(0),
        PACKED_POSITIONS_KEY: torch.cat([torch.arange(len(document)) for document in documents]).unsqueeze(0),
        PACKED_CU_SEQ_LENS_KEY: torch.cat([ends.new_zeros(1), ends]).to(torch.int32),
        PACKED_MAX_LENGTH_KEY: max(len(document) for document in documents),
        PACKED_ROW_TOKENS_KEY: torch.tensor(row_tokens),
        PACKED_SLOT_INDEX_KEY: torch.tensor(slot_index + [total - 1] * spare),
        PACKED_SLOT_TARGETS_KEY: torch.tensor(targets + [pad_token_id] * spare),
        PACKED_SLOT_ROWS_KEY: torch.tensor(slot_rows + [0] * spare),
        PACKED_SLOT_COLUMNS_KEY: torch.tensor(slot_columns + [0] * spare),
        PACKED_SLOT_LIVE_KEY: torch.tensor(slot_live + [0] * spare),
    }


@dataclass
class OfflineGRPOPackedDataCollator(OfflineGRPODataCollatorWithPadding):
    """The padded layout plus the batch as one flattened varlen row (:func:`build_packed_layout`), built here, in the
    loader's workers, so the loss forward reads no lengths off the device."""

    bucketed: bool = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            **super().__call__(features),
            **build_packed_layout(features, self.pad_token_id, bucketed=self.bucketed),
        }


@dataclass
class OfflineGRPOCPDataCollatorWithPadding:
    """Right-pad whole rows so CP attention never sees a pad before a real token; the labels and the optional
    reference grid are indexed by the target token's position in ``input_ids``."""

    pad_token_id: int = 0
    cp_size: int = 1

    def __post_init__(self):
        if self.cp_size < 1:
            raise ValueError(f"cp_size must be positive, got {self.cp_size}")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        has_reference = _has_reference_rows(features)

        rows: list[list[int]] = []
        labels: list[list[int]] = []
        references: list[list[float]] = []
        for row in features:
            prompt = row["prompt_input_ids"]
            completion = row["completion_input_ids"]
            rows.append([*prompt, *(completion or [self.pad_token_id])])
            labels.append(
                [LABEL_IGNORE_INDEX] * len(prompt) + (list(completion) if completion else [LABEL_IGNORE_INDEX])
            )
            if has_reference:
                values = row[REF_PER_TOKEN_LOGPS_COLUMN]
                references.append([0.0] * len(prompt) + list(values or [0.0]))

        width = max(len(row) for row in rows)
        width = max(self.cp_size, ((width + self.cp_size - 1) // self.cp_size) * self.cp_size)
        token_rows = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(token_rows)
        target_rows = torch.full_like(token_rows, LABEL_IGNORE_INDEX)
        reference_rows = torch.zeros((len(rows), width), dtype=torch.float32) if has_reference else None
        for index, (tokens, targets) in enumerate(zip(rows, labels, strict=True)):
            token_rows[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            target_rows[index, : len(targets)] = torch.tensor(targets, dtype=torch.long)
            attention[index, : len(tokens)] = 1
            if not features[index]["completion_input_ids"]:
                attention[index, len(features[index]["prompt_input_ids"])] = 0
            if reference_rows is not None:
                reference_rows[index, : len(references[index])] = torch.tensor(references[index], dtype=torch.float32)

        output = {
            "input_ids": token_rows,
            "attention_mask": attention,
            "labels": target_rows,
            **_group_tensors(features),
        }
        if reference_rows is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = reference_rows
        return output
