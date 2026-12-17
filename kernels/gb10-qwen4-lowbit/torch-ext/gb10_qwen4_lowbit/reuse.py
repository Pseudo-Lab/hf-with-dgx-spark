"""Opt-in single-owner reuse of individual routed outputs within a prompt family."""

from contextlib import contextmanager
from typing import NamedTuple

import torch

from . import front


class _Record(NamedTuple):
    x: torch.Tensor
    stamps: torch.Tensor
    y: torch.Tensor


class _Counts(NamedTuple):
    rows: int
    hits: int
    jobs: int
    kept: int
    anchor_bytes: int


def _stamps(binding, ids, gates, order, plan):
    # Only called on valid, contiguous [n,8] views after the checked sort.
    _, functions, launch = binding
    s = torch.empty_like(ids)
    launch(functions["expert_stamps"], len(ids), 32, ids, gates, order, plan[0], s)
    return s


def _filter(binding, x, stamps, old, order, plan):
    _, functions, launch = binding
    offsets, jobs, sizes, mid, long = plan
    hits = x.new_empty(len(x), dtype=torch.bool)
    totals = x.new_zeros(7, dtype=torch.int32)
    launch(
        functions["expert_equal"],
        len(x),
        32,
        x,
        stamps,
        old.x,
        old.stamps,
        hits,
        totals,
        control=len(old.x),
    )
    kept = offsets.new_empty((6, jobs[0].numel())).unbind()
    for k, size in enumerate(sizes[:6]):
        if size:
            launch(
                functions["expert_filter"],
                size,
                32,
                offsets,
                order,
                hits,
                jobs[k],
                kept[k],
                totals,
                control=k,
            )
    counts = totals.tolist()
    if not (
        0 <= counts[6] <= min(len(x), len(old.x))
        and all(0 <= counts[k] <= sizes[k] for k in range(6))
        and (sum(counts[:6]) == 0) == (counts[6] == len(x))
    ):
        raise RuntimeError("Invalid private expert work list")
    return (offsets, kept, counts[:6] + sizes[6:], mid, long), hits, counts[6]


def _supports(up, down):
    from . import microscale, trellis
    from .exponent import Exponents

    if not front._padded_pair(up, down):
        return False
    if type(up) is type(down) is Exponents:
        return up.bits == down.bits == 11
    return all(
        type(w) is microscale.Expert
        or (
            type(w) is trellis.Expert
            and w.bits == 3
            and getattr(w, "rust_w3", False) is True
        )
        for w in (up, down)
    )


class _Call:
    def __init__(self, experts, bank, n):
        self.experts = experts
        self.bank = bank
        self.n = n
        self.hits = self.jobs = self.kept = self.layers = 0
        self.next = []

    def select(self, binding, x, ids, gates, up, down, act, order, plan):
        layer = self.layers
        if layer >= len(self.experts) or len(x) != self.n:
            raise RuntimeError("Unexpected expert call")
        expected = self.experts[layer]
        if any(
            now is not then for now, then in zip((up, down, act), expected, strict=True)
        ):
            raise RuntimeError("Expert projections changed")
        self.layers += 1
        self.jobs += sum(plan[2][:6])
        stamps = _stamps(binding, ids, gates, order, plan)
        if not self.bank:
            self.kept = self.jobs

            def save(y):
                self.next.append(_Record(x.clone(), stamps, y.clone()))
                return y

            return plan, False, save

        old = self.bank[layer]
        plan, hits, count = _filter(binding, x, stamps, old, order, plan)
        self.hits += count
        self.kept += sum(plan[2][:6])

        def restore(y):
            # Fully covered hits may come from a longer anchor. Never
            # return views into bank storage to a downstream operator.
            if count == len(x):
                return old.y[: len(x)].clone()
            if count:
                r = min(len(x), len(old.y))
                torch.where(hits[:r, None], old.y[:r], y[:r], out=y[:r])
            return y

        return plan, count == len(x), restore


class _Session:
    def __init__(self, runner):
        self.experts = tuple(
            (e.up, e.down, e.act_fn)
            for e in (layer.mlp.experts for layer in runner.text.layers)
        )
        if len(self.experts) != 40 or not all(
            _supports(u, d) for u, d, _ in self.experts
        ):
            raise ValueError("Expected 40 supported Qwen4 expert pairs")
        self.bank = []
        self.counts = []
        self.size = 0

    @contextmanager
    def prefill(self, ids, cache, deferred):
        if (
            not 13 <= ids.size(1) <= 32768
            or cache is not None
            or deferred is not None
            or front._PROMPTS.get() is not None
            or front._DEVICE_PLAN.get()
            or front._ACTIVE.get() is None
            or not front._GROUP_NATIVE.get()
            or front._ROW_CACHE.get() is not None
            or torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError(
                "Use one fresh prompt of 13..32768 tokens with native expert dispatch"
            )
        call = _Call(self.experts, self.bank, ids.size(1))
        token = front._ROW_CACHE.set(call)
        try:
            yield
            if call.layers != 40 or (not self.bank and len(call.next) != 40):
                raise RuntimeError("Incomplete expert prefill")
            if not self.bank:
                self.bank = call.next
                self.size = sum(t.nbytes for row in self.bank for t in row)
            self.counts.append(
                _Counts(call.n * 40, call.hits, call.jobs, call.kept, self.size)
            )
        finally:
            front._ROW_CACHE.reset(token)


@contextmanager
def scope(runner):
    """Within one trusted group of requests, keep the first prefill's expert rows."""
    from .prefill_graph import _validate_owner

    _validate_owner(runner)
    if runner._expert_rows is not None or runner._prefill_graphs:
        raise RuntimeError(
            "Use an idle decoder without prefill graphs or another row cache"
        )
    session = _Session(runner)
    runner._expert_rows = session
    try:
        yield session.counts
    finally:
        runner._expert_rows = None
        session.bank.clear()
