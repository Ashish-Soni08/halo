"""CUDA graphs of a packed offline-GRPO micro-batch's forward and backward, one per packed width, captured before the
first step and replayed in its place: a micro-batch of a few hundred tokens otherwise spends most of its step launching
kernels from the host while the GPU idles."""

import logging
from collections.abc import Callable

import torch
from datasets import Dataset
from torch import nn

from halo.data.collators.offline_grpo import PACKED_TOKENS_KEY, build_packed_layout, packed_token_bucket
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The widest packed micro-batch replayed from a graph; a wider one runs eagerly, where the GPU, not the host, is busy.
GRAPHED_MICROBATCH_TOKENS = 8192
# Eager runs of each graph's work on a side stream before its capture, so lazy inits and compiles stay out of it.
_WARMUP_RUNS = 2
_LENGTH_SCAN_ROWS = 4096
# The loss inputs that are not batch columns, replayed as 0-dim device tensors.
NORMALIZER_KEY = "normalizer"
MIN_LOG_PROB_KEY = "min_log_prob"
LOSS_SCALE_KEY = "loss_scale"


def packed_document_lengths(dataset: Dataset) -> list[int]:
    """Each row's packed document length: its prompt plus ``max(completion tokens, 1)``."""
    lengths = []
    columns = ["prompt_input_ids", "completion_input_ids"]
    for batch in dataset.select_columns(columns).with_format("arrow").iter(batch_size=_LENGTH_SCAN_ROWS):
        prompts, completions = (batch.column(name).combine_chunks().value_lengths().to_pylist() for name in columns)
        lengths += [prompt + max(completion, 1) for prompt, completion in zip(prompts, completions, strict=True)]
    return lengths


def resolve_graph_widths(lengths: list[int], rows: int, limit: int = GRAPHED_MICROBATCH_TOKENS) -> list[int]:
    """The packed widths a micro-batch of ``rows`` of these document ``lengths`` can take, up to ``limit``: every row's
    own width at one row, else every bucket between the narrowest and the widest ``rows`` rows can fill."""
    if rows == 1:
        widths = {packed_token_bucket(length + 1) for length in lengths}
    else:
        ordered = sorted(lengths)
        narrowest = packed_token_bucket(sum(ordered[:rows]) + 1)
        widest = packed_token_bucket(sum(ordered[-rows:]) + 1)
        widths, width = set(), narrowest
        while width <= widest:
            widths.add(width)
            width = packed_token_bucket(width + 1)
    return sorted(width for width in widths if width <= limit)


def build_example_batch(width: int, rows: int, pad_token_id: int, device: torch.device) -> dict:
    """A packed batch of ``rows`` rows filling ``width`` exactly (its padding document one token), with the columns the
    loss reads, for the warm-up runs and the capture."""
    real = width - 1
    sizes = [real // rows + (1 if row < real % rows else 0) for row in range(rows)]
    features = [
        {"prompt_input_ids": [pad_token_id], "completion_input_ids": [pad_token_id] * (size - 1)} for size in sizes
    ]
    layout = build_packed_layout(features, pad_token_id, bucketed=True)
    if layout[PACKED_TOKENS_KEY].shape[1] != width:
        raise ValueError(f"Packed width {width} is no bucket of packed_token_bucket; graph widths must be buckets.")
    batch = {key: value.to(device) for key, value in layout.items() if torch.is_tensor(value)}
    batch["advantage"] = torch.full((rows,), 0.5, device=device)
    batch["group_size"] = torch.ones(rows, dtype=torch.long, device=device)
    return batch


class MicrobatchGraphs:
    """One graph per width, all in one memory pool. A replay reads the static copy of a batch and adds its gradients
    into buffers it pins as the parameters' ``.grad``; ``run(static, width)`` returns the scaled loss and the values
    the caller records, from inside the capture."""

    def __init__(self, params: list[nn.Parameter], run: Callable[[dict, int], tuple[torch.Tensor, dict]]):
        self._params = params
        self._grads = [torch.zeros_like(param) for param in params]
        self._run = run
        self._pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, dict, torch.Tensor, dict]] = {}

    def __contains__(self, width: int) -> bool:
        return width in self._graphs

    def capture(self, width: int, example: dict) -> None:
        """Capture ``width``'s graph over a static copy of ``example``. Its warm-up runs leave gradients in the
        buffers, which :meth:`finish_capture` clears."""
        static = {key: value.clone() for key, value in example.items()}
        self.point_grads()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(_WARMUP_RUNS):
                loss, _ = self._run(static, width)
                loss.backward()
                # A live loss keeps its autograd graph's AccumulateGrad nodes on this stream, which the capture
                # would then wait on through the legacy stream.
                del loss
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            loss, values = self._run(static, width)
            loss.backward()
            loss = loss.detach()
            values = {key: value.detach() for key, value in values.items()}
        self._graphs[width] = (graph, static, loss, values)

    def finish_capture(self) -> None:
        torch._foreach_zero_(self._grads)
        for param in self._params:
            param.grad = None
        if is_global_main_process():
            logger.info(f"Captured {len(self._graphs)} micro-batch graphs, widths {sorted(self._graphs)}.")

    def replay(self, width: int, batch: dict) -> tuple[torch.Tensor, dict]:
        """Copy ``batch`` (device tensors, or Python floats for the 0-dim inputs) in and replay ``width``'s graph."""
        graph, static, loss, values = self._graphs[width]
        for key, target in static.items():
            source = batch[key]
            if torch.is_tensor(source):
                target.copy_(source, non_blocking=True)
            else:
                target.fill_(source)
        self.point_grads()
        graph.replay()
        return loss, values

    def point_grads(self) -> None:
        """Make each parameter's ``.grad`` its buffer, holding what the window accumulated so far: zero after a step
        cleared it, the eager micro-batch's gradient where one ran first."""
        stale = [
            (param, grad) for param, grad in zip(self._params, self._grads, strict=True) if param.grad is not grad
        ]
        if not stale:
            return
        cleared = [grad for param, grad in stale if param.grad is None]
        held = [(param.grad, grad) for param, grad in stale if param.grad is not None]
        if cleared:
            torch._foreach_zero_(cleared)
        if held:
            torch._foreach_copy_([grad for _, grad in held], [source for source, _ in held])
        for param, grad in stale:
            param.grad = grad


class MicrobatchGraphMixin:
    """Mixed in between ``DistributedTrainerMixin`` and ``Trainer``, so the step bookkeeping runs either way: a
    micro-batch the host's ``_replayed_training_step`` replays skips the inherited forward and backward."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = self._replayed_training_step(model, inputs, num_items_in_batch)
        if loss is None:
            loss = super().training_step(model, inputs, num_items_in_batch)
        return loss
