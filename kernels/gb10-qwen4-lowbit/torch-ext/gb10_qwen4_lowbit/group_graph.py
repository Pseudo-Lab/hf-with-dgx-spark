"""Exact-length grouped Qwen4 prefills on the owning 32-slot stream."""

from contextlib import contextmanager

import torch

from . import checks, front
from . import prefill_graph as pg
from . import prefill_group as groups


def validate(worker, lengths):
    groups._job_bounds(lengths)
    runner = worker.runner
    if (
        torch.cuda.is_current_stream_capturing()
        or len(lengths) > min(worker.width, worker.prefill_group)
        or runner._expert_rows is not None
        or any(
            not (w.bits == 3 and getattr(w, "rust_w3", False))
            for layer in runner.text.layers
            for w in (layer.mlp.experts.up, layer.mlp.experts.down)
        )
    ):
        raise ValueError("Prepare a bounded group on an idle CUDA Rust cyclic W3 model")


@contextmanager
def pending():
    token = groups._PADDED.set(True)
    try:
        with front.device_plan():
            yield
    finally:
        groups._PADDED.reset(token)


def verify(records, limits):
    if (
        not records
        or len(records) != 40
        or any(
            len(row) != 8
            or row[6] != limits[6]
            or not 1 <= row[7] <= limits[7]
            or any(
                not 0 <= n <= cap for n, cap in zip(row[:6], limits[:6], strict=True)
            )
            for row in records
        )
    ):
        raise RuntimeError("Incomplete or oversized expert job list")


class Plan:
    """Results are borrowed only until the FIFO copies them into its slots."""

    def __init__(self, runner, lengths):
        self.device = runner.device
        self.stream = runner.stream
        self.lengths = lengths
        self.bounds = groups._job_bounds(lengths)
        self._pending = []
        self._inputs = tuple(
            ((torch.arange(n, device=self.device) * 193 + 17 * i + 101) % 247999).view(
                1, n
            )
            for i, n in enumerate(lengths)
        )
        self._ptrs = tuple(x.data_ptr() for x in self._inputs)
        first = [x.clone() for x in self._inputs]
        other = [x.flip(1).clone() for x in self._inputs]
        for v in other:
            v[:, 1::5] = 248044
            v[:, -1] = 248319
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side), pending(), front.observe() as hits:
            for rows in (first, other):
                groups.packed(runner, rows)
            caches = [pg._fresh_cache(runner.text.config, self.device) for _ in lengths]
        self.stream.wait_stream(side)
        if hits.count("packed_device_jobs") != 80:
            raise RuntimeError("Missing W3 expert schedule")
        mark = checks._CAPTURING.set(True)
        side.wait_stream(self.stream)
        try:
            with (
                pending(),
                runner.attention.prompt._capture_equations(),
                torch.cuda.graph(self.graph, stream=side),
            ):
                for cache in caches:
                    for layer in cache.layers:
                        if hasattr(layer, "cumulative_length_linear"):
                            layer.cumulative_length_linear.zero_()
                self._result = groups.packed(
                    runner, self._inputs, caches=caches, deferred=self._pending
                )
        finally:
            checks._CAPTURING.reset(mark)
        # Probe with different IDs before accepting the plan, including a
        # repeat of its first shape. Never compare user inputs in deployment.
        with front.device_plan(False):
            for rows in (other, first):
                expected = groups.packed(runner, rows)
                for record in self._pending:
                    record.fill_(-1)
                for a, b in zip(self.replay(rows), expected, strict=True):
                    pg._compare((a, None), (b, None))
                del expected

    def replay(self, prompts):
        if (
            len(prompts) != len(self.lengths)
            or torch.cuda.current_stream(self.device) != self.stream
            or torch.cuda.is_current_stream_capturing()
            or not checks.supported(self.device)
            or any(
                not isinstance(x, torch.Tensor)
                or x.shape != (1, n)
                or x.device != self.device
                or x.dtype != torch.int64
                or not x.is_contiguous()
                or x.is_neg()
                or dst.data_ptr() != ptr
                for x, n, dst, ptr in zip(
                    prompts, self.lengths, self._inputs, self._ptrs, strict=True
                )
            )
        ):
            raise RuntimeError("Unexpected grouped prompt or CUDA stream")
        for dst, x in zip(self._inputs, prompts, strict=True):
            dst.copy_(x)
        self.graph.replay()
        verify(front._check_pending(self._pending), self.bounds)
        front._hit("group_prefill_replay")
        return self._result
