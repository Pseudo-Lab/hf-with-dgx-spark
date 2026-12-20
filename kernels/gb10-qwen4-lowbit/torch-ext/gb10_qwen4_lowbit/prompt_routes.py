"""Stable prompt permutations and six padded job lists for the staged Qwen4 prefill."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

import torch

from . import front, kernels, refine

_GEOMETRY = {128: 256, 512: 512, 1024: 512, 2048: 1024}
_ACTIVE = ContextVar("gb10_prompt_routes", default=False)
_PENDING = ContextVar("gb10_prompt_route_checks", default=None)


def _assign(binding, labels):
    """Only private tensors, never accept external route tables."""
    if not (
        isinstance(labels, torch.Tensor)
        and labels.is_cuda
        and labels.ndim == 2
        and 13 <= len(labels) <= 2048
    ):
        raise ValueError("Expected 13 to 2048 eight-expert CUDA routes")
    n = len(labels)
    dev = torch.device("cuda", torch.cuda.current_device())
    refine._tensor(labels, (n, 8), torch.int64, dev, 8)
    count = n * 8
    _, functions, launch = binding
    width = next(i for i in _GEOMETRY if i >= n)
    name = f"prompt_routes_{width}"
    # One allocation for the inverse, expert offsets, six job queues
    # and length checks. Only the eight-word check survives this layer.
    order = labels.new_empty((count,))
    storage = labels.new_empty((count + 256 + 6 * 768,), dtype=torch.int32)
    inverse, offsets, jobs = storage.split((count, 256, 6 * 768))
    jobs = jobs.view(6, 768)
    summary = labels.new_empty((8,), dtype=torch.int32)
    launch(
        functions[name],
        1,
        _GEOMETRY[width],
        labels,
        order,
        inverse,
        offsets,
        jobs,
        summary,
        control=count,
    )
    front._hit(name)
    return order, inverse, offsets, jobs, summary


def staged(binding, ids):
    pending = _PENDING.get()
    if pending is None:
        raise RuntimeError("Missing prompt validation scope")
    order, inverse, offsets, jobs, summary = _assign(binding, ids)
    pending.append(summary)
    return (
        order,
        inverse,
        (offsets, jobs.unbind(), kernels._job_limits(ids.numel()), 32, 64),
    )


@cache
@torch.inference_mode()
def _check(context, dev):
    from cuda.bindings import driver as cu

    binding = (*front._functions(context, dev.index), front._launch)
    for n, threads in _GEOMETRY.items():
        err, limit = cu.cuFuncGetAttribute(
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            binding[1][f"prompt_routes_{n}"],
        )
        if err != cu.CUresult.CUDA_SUCCESS or limit < threads:
            raise RuntimeError("Insufficient resources for prompt route scan")
        ix = torch.arange(8 * n, device=dev)
        labels = (ix * 17 % 256).view(n, 8)
        labels[32:] %= 8
        labels[:1] = torch.arange(248, 256, device=dev)
        order, inverse, offsets, jobs, summary = _assign(binding, labels)
        _, ref = kernels.schedule(labels, checked=True)
        expected = torch.argsort(labels.flatten(), stable=True)
        if not (
            torch.equal(order, expected)
            and torch.equal(inverse[expected], ix)
            and torch.equal(offsets, ref[0])
            and summary.tolist() == ref[2]
            and all(
                torch.equal(line[:c], baseline[:c]) and bool((line[c:] == -1).all())
                for line, baseline, c in zip(jobs, ref[1], ref[2][:6], strict=True)
            )
        ):
            raise RuntimeError("Changed order, inverse, offsets or prompt jobs")


@contextmanager
def enabled():
    """Use inside a ready staged W3 or lossless BF16 session, before the first request."""
    from cuda.bindings import driver as cu

    dev = torch.device("cuda", torch.cuda.current_device())
    status, context = cu.cuCtxGetCurrent()
    if (
        status != cu.CUresult.CUDA_SUCCESS
        or not int(context)
        or torch.cuda.is_current_stream_capturing()
        or (front._GATE_TABLE.get() is None and front._EXP_GATE.get() is None)
        or _PENDING.get() is not None
    ):
        raise RuntimeError("Expected a ready fused W3 or staged BF16 prefill")
    _check(int(context), dev)
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


class Captured:
    """Keep every extra buffer alive and qualify against host scheduling once."""

    def __init__(self, runner, n):
        from . import prompt_mix

        if not 13 <= n <= 2048:
            raise ValueError("Staged prompt graphs require 13..2048 tokens")
        self.mixer = None
        if n >= 256:
            self.mixer = prompt_mix._PLAN.get()
            if self.mixer is None or self.mixer[0] is not runner:
                raise ValueError("Long staged graphs need the owner's prompt mixer")
        self.columns = front._STAGED.get()
        self.w3 = front._GATE_TABLE.get()
        self.bf16 = front._EXP_GATE.get()
        self.silu = runner.tables[0]
        self.ptr = self.silu.data_ptr()
        if not (
            self.silu is not None
            and (
                (
                    self.w3 is self.silu
                    and self.bf16 is None
                    and self.columns is not None
                )
                or (self.bf16 is self.silu and self.w3 is None and self.columns is None)
            )
        ):
            raise RuntimeError("Expected the owning decoder's staged projections")
        self.validate()

    def validate(self):
        from . import prompt_mix

        if not (
            _ACTIVE.get()
            and (self.mixer is None or prompt_mix._PLAN.get() is self.mixer)
            and _PENDING.get() is None
            and self.silu.data_ptr() == self.ptr
            and front._STAGED.get() is self.columns
            and front._GATE_TABLE.get() is self.w3
            and front._EXP_GATE.get() is self.bf16
            and (self.columns is None or self.columns.ready())
        ):
            raise RuntimeError(
                "Staged prefill graph outlived its weights or route scope"
            )

    @contextmanager
    def control(self):
        self.validate()
        mark = _ACTIVE.set(False)
        try:
            yield
        finally:
            _ACTIVE.reset(mark)
