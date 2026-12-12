"""Offline GRPO's packed rows: the collator's varlen layout scores each row's completion tokens from the positions the
padded path scores them at, each scored slot carried as a one-token row reduces to the padded objective under every
loss type, and the graph widths cover every micro-batch the run's rows can make."""

import itertools
import random
from types import SimpleNamespace

import pytest
import torch

from halo.data.collators.offline_grpo import (
    PACKED_CU_SEQ_LENS_KEY,
    PACKED_MAX_LENGTH_KEY,
    PACKED_POSITIONS_KEY,
    PACKED_ROW_TOKENS_KEY,
    PACKED_SLOT_COLUMNS_KEY,
    PACKED_SLOT_INDEX_KEY,
    PACKED_SLOT_LIVE_KEY,
    PACKED_SLOT_ROWS_KEY,
    PACKED_SLOT_TARGETS_KEY,
    PACKED_TOKENS_KEY,
    OfflineGRPODataCollatorWithPadding,
    OfflineGRPOPackedDataCollator,
    build_packed_layout,
    packed_token_bucket,
)
from halo.trainers.grpo.objective.offline_loss import (
    LOSS_TYPES,
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
)
from halo.trainers.grpo.offline.microbatch_graphs import build_example_batch, resolve_graph_widths
from halo.trainers.grpo.offline.offline_rules import supports_packed_rows

PAD = 0
MAX_COMPLETION = 16
MIN_LOG_PROB = -1.0


def _features(seed: int, rows: int, *, empty_row: int | None = None) -> list[dict]:
    generator = random.Random(seed)
    features = []
    for row in range(rows):
        prompt = [generator.randrange(1, 100) for _ in range(generator.randrange(1, 6))]
        completion = (
            [] if row == empty_row else [generator.randrange(1, 100) for _ in range(generator.randrange(1, 9))]
        )
        features.append(
            {
                "prompt_input_ids": prompt,
                "completion_input_ids": completion,
                "group_id": row // 2,
                "group_size": generator.choice([1, 2, 4]),
                "advantage": generator.uniform(-1, 1),
            }
        )
    return features


@pytest.mark.parametrize("bucketed", [False, True])
def test_layout_scores_each_completion_token_from_the_position_before_it(bucketed):
    features = _features(0, 5, empty_row=2)
    layout = build_packed_layout(features, PAD, bucketed=bucketed)
    tokens, positions = layout[PACKED_TOKENS_KEY][0], layout[PACKED_POSITIONS_KEY][0]
    cu_seq_lens = layout[PACKED_CU_SEQ_LENS_KEY]
    width = tokens.numel()
    real = sum(len(f["prompt_input_ids"]) + max(len(f["completion_input_ids"]), 1) for f in features)
    assert width == (packed_token_bucket(real + 1) if bucketed else real + 1)
    # One document per row, then the padding document; positions restart at every boundary.
    assert cu_seq_lens.dtype == torch.int32 and cu_seq_lens.numel() == len(features) + 2
    assert int(cu_seq_lens[-1]) == width and int(cu_seq_lens[-2]) == real
    for start, end in itertools.pairwise(cu_seq_lens.tolist()):
        assert positions[start:end].tolist() == list(range(end - start))
    assert layout[PACKED_MAX_LENGTH_KEY] == int(cu_seq_lens.diff().max())

    index, targets = layout[PACKED_SLOT_INDEX_KEY], layout[PACKED_SLOT_TARGETS_KEY]
    rows, columns, live = (
        layout[key] for key in (PACKED_SLOT_ROWS_KEY, PACKED_SLOT_COLUMNS_KEY, PACKED_SLOT_LIVE_KEY)
    )
    assert index.numel() == targets.numel() == rows.numel() == width
    padded = OfflineGRPODataCollatorWithPadding(pad_token_id=PAD)(features)
    completion_ids, completion_mask = padded["completion_input_ids"], padded["completion_attention_mask"]
    scored = 0
    for row, feature in enumerate(features):
        width_row = max(len(feature["completion_input_ids"]), 1)
        slots = (rows == row).nonzero().flatten()[:width_row]
        # The token after each scored position is the target, and the target is the padded window's token.
        assert torch.equal(tokens[index[slots] + 1], targets[slots])
        assert torch.equal(targets[slots], completion_ids[row, columns[slots]])
        assert torch.equal(live[slots], completion_mask[row, columns[slots]])
        scored += width_row
    assert int(live[scored:].sum()) == 0 and torch.equal(index[scored:], torch.full_like(index[scored:], width - 1))
    assert torch.equal(layout[PACKED_ROW_TOKENS_KEY], completion_mask.sum(dim=1))


def test_packed_collator_keeps_the_padded_batch():
    features = _features(1, 3)
    padded = OfflineGRPODataCollatorWithPadding(pad_token_id=PAD)(features)
    packed = OfflineGRPOPackedDataCollator(pad_token_id=PAD, bucketed=True)(features)
    for key, value in padded.items():
        assert torch.equal(packed[key], value), key
    # Every added key is an integer tensor or the varlen bound, so the batch's trained content is the padded one's.
    for key in set(packed) - set(padded):
        assert isinstance(packed[key], int) or not packed[key].is_floating_point(), key


def _padded_loss(logps, batch, loss_type, normalizer):
    advantages = batch["advantage"]
    per_token, values = offline_token_objective(
        clamp_negative_advantage_logps(logps, advantages, MIN_LOG_PROB),
        logps,
        advantages,
        policy_gradient_formulation="prob_weighted",
    )
    mask = batch["completion_attention_mask"].float()
    loss = offline_loss(
        per_token,
        mask,
        batch["group_size"],
        loss_type=loss_type,
        max_completion_length=MAX_COMPLETION,
        normalizer=normalizer,
    )
    return loss, values


def _slot_loss(logps, batch, loss_type, normalizer):
    """The trainer's packed reduction (``_packed_rows_loss``) over slot log-probs gathered from the padded window."""
    rows, columns = batch[PACKED_SLOT_ROWS_KEY], batch[PACKED_SLOT_COLUMNS_KEY]
    slot_logps = logps[rows, columns].unsqueeze(1)
    advantages = batch["advantage"].index_select(0, rows)
    per_token, values = offline_token_objective(
        clamp_negative_advantage_logps(slot_logps, advantages, torch.tensor(MIN_LOG_PROB)),
        slot_logps,
        advantages,
        policy_gradient_formulation="prob_weighted",
    )
    loss = offline_loss(
        per_token,
        batch[PACKED_SLOT_LIVE_KEY].unsqueeze(1).float(),
        batch["group_size"].index_select(0, rows),
        loss_type=loss_type,
        max_completion_length=MAX_COMPLETION,
        row_token_counts=batch[PACKED_ROW_TOKENS_KEY].index_select(0, rows),
        normalizer=normalizer,
    )
    return loss, values


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_slot_rows_reduce_to_the_padded_objective(loss_type):
    features = _features(2, 6, empty_row=4)
    batch = OfflineGRPOPackedDataCollator(pad_token_id=PAD, bucketed=True)(features)
    # A micro-batch's share of a two-micro-batch step, as the train loop hands it.
    normalizer = 0.5 * offline_loss_normalizer(
        batch["completion_attention_mask"].sum(dim=1).float(),
        batch["group_size"],
        loss_type=loss_type,
        max_completion_length=MAX_COMPLETION,
    )
    window = -torch.rand(batch["completion_input_ids"].shape, generator=torch.Generator().manual_seed(3)) * 3
    padded_logps = window.clone().requires_grad_()
    slot_window = window.clone().requires_grad_()
    padded, _ = _padded_loss(padded_logps, batch, loss_type, normalizer)
    packed, _ = _slot_loss(slot_window, batch, loss_type, normalizer)
    torch.testing.assert_close(packed, padded, rtol=1e-6, atol=1e-7)
    padded.backward()
    packed.backward()
    mask = batch["completion_attention_mask"].bool()
    torch.testing.assert_close(slot_window.grad[mask], padded_logps.grad[mask], rtol=1e-6, atol=1e-7)


def test_graph_widths_cover_every_micro_batch():
    generator = random.Random(4)
    lengths = [generator.randrange(20, 700) for _ in range(40)]
    one_row = resolve_graph_widths(lengths, 1)
    assert one_row == sorted({packed_token_bucket(length + 1) for length in lengths})
    rows = 3
    widths = resolve_graph_widths(lengths, rows, limit=10**6)
    for batch in itertools.islice(itertools.combinations(lengths, rows), 2000):
        assert packed_token_bucket(sum(batch) + 1) in widths
    assert all(width <= 1024 for width in resolve_graph_widths(lengths, rows, limit=1024))


@pytest.mark.parametrize("width", [64, 576, 1152])
def test_example_batch_fills_its_width(width):
    batch = build_example_batch(width, 4, PAD, torch.device("cpu"))
    assert batch[PACKED_TOKENS_KEY].shape == (1, width)
    assert int(batch[PACKED_CU_SEQ_LENS_KEY][-1] - batch[PACKED_CU_SEQ_LENS_KEY][-2]) == 1
    assert batch["advantage"].shape == batch["group_size"].shape == (4,)


@pytest.mark.parametrize(
    ("packed_rows", "world_size", "expected"),
    [(None, "1", True), (None, "4", False), (True, "4", True), (False, "1", False)],
)
def test_unset_packed_rows_turn_on_only_on_one_process(monkeypatch, packed_rows, world_size, expected):
    monkeypatch.setenv("WORLD_SIZE", world_size)
    assert supports_packed_rows(SimpleNamespace(packed_rows=packed_rows), None) is expected


def test_context_and_pipeline_parallelism_never_pack(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    for cp, pp in ((True, False), (False, True)):
        config = SimpleNamespace(is_cp_mode=cp, is_pp_mode=pp)
        assert not supports_packed_rows(SimpleNamespace(packed_rows=True), config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
