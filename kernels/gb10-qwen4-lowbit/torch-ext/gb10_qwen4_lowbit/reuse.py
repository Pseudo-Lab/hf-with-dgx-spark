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
    routes: int = 0
    bypassed: bool = False


def _stamps(binding, ids, gates, order, plan):
    # Only called on valid, contiguous [n,8] views after the checked sort.
    _, functions, launch = binding
    s = torch.empty_like(ids)
    launch(functions["expert_stamps"], len(ids), 32, ids, gates, order, plan[0], s)
    return s


def _compare(binding, x, stamps, old):
    _, functions, launch = binding
    hits = x.new_empty(len(x), dtype=torch.bool)
    # A row is appended at most once. Only read entries below the counter.
    work = x.new_empty(7 + len(x), dtype=torch.int32)
    work[:7].zero_()
    launch(
        functions["expert_equal"],
        len(x),
        32,
        x,
        stamps,
        old.x,
        old.stamps,
        hits,
        work,
        control=len(old.x),
    )
    return hits, work


def _compact(binding, hits, order, stamps, plan, misses):
    from . import kernels

    _, functions, launch = binding
    offsets, jobs, _, mid, long = plan
    ranks = order.new_empty(order.numel(), dtype=torch.int32)
    counts = offsets.new_empty((2, 256))
    launch(functions["expert_rank_rows"], 256, 32, offsets, order, hits, ranks, counts)
    # A 64-row group may now contain one selected token, but must not
    # switch to a one-token dot product or a three-way reduction.
    ends = offsets.new_empty(256)
    tasks = offsets.new_empty((6, jobs[0].numel()))
    sizes = offsets.new_empty(8)
    kernels._jobs[(1,)](
        counts[0],
        ends,
        tasks,
        sizes,
        mid,
        long,
        MAX_ROWS=32768,
        STRIDE=tasks.shape[1],
        Original=counts[1],
        num_warps=4,
    )
    stats = sizes.tolist()
    rows = stats[6]
    if not (
        8 * misses <= rows <= order.numel()
        and 0 < stats[7] <= len(hits)
        and all(0 <= s <= tasks.shape[1] for s in stats[:6])
    ):
        raise RuntimeError("Invalid compact group count")
    selected = order.new_empty(rows)
    launch(
        functions["expert_remap"], len(hits), 32, order, stamps, ranks, ends, selected
    )
    return selected, (ends, tasks.unbind(), stats, mid, long)


def _sparse(binding, x, gates, old, misses, selected, plan, up, down, act):
    # selected indexes the original assignments, not a packed token list.
    # Give the inverse map its original size. All eight entries of every
    # missed row are written by fanout, and only those entries are read.
    from . import kernels

    _, functions, launch = binding
    values = x.new_empty((len(selected), 2048))
    inverse = selected.new_empty((len(x), 8), dtype=torch.int32)
    launch(functions["fanout"], len(selected) * 2, 128, x, selected, values, inverse)
    u, v = kernels.grouped(values, up, plan).chunk(2, -1)
    activated = act(u) * v
    del u, v, values
    projections = kernels.grouped(activated, down, plan)
    live = misses.long()
    vals = gates.index_select(0, live)
    positions = inverse.index_select(0, live)
    updates = x.new_empty((len(live), 2048))
    launch(functions["mix"], len(live) * 2, 128, projections, vals, positions, updates)
    result = torch.empty_like(x)
    n = min(len(result), len(old.y))
    result[:n].copy_(old.y[:n])
    result.index_copy_(0, live, updates)
    return result


def _filter(binding, x, stamps, old, order, plan):
    _, functions, launch = binding
    offsets, jobs, sizes, mid, long = plan
    hits, totals = _compare(binding, x, stamps, old)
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
    counts = totals[:7].tolist()
    counts[6] = len(x) - counts[6]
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
    def __init__(self, experts, bank, n, *, compact=False):
        self.compact = compact
        self.stopped = False
        self.routes = 0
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
        if self.compact and self.stopped:
            self.kept += sum(plan[2][:6])
            self.routes += len(x) * 8
            return plan, False, lambda y: y
        stamps = _stamps(binding, ids, gates, order, plan)
        if not self.bank:
            self.kept = self.jobs
            self.routes += len(x) * 8

            def save(y):
                self.next.append(_Record(x.clone(), stamps, y.clone()))
                return y

            return plan, False, save

        old = self.bank[layer]
        if self.compact:
            hits, work = _compare(binding, x, stamps, old)
            n = work[6].item()
            if not max(0, len(x) - len(old.x)) <= n <= len(x):
                raise RuntimeError("Invalid sparse miss count")
            self.hits += len(x) - n
            if not n:
                return plan, True, lambda _: old.y[: len(x)].clone()
            if n * 4 >= len(x) * 3:
                self.stopped = layer >= 2
                self.kept += sum(plan[2][:6])
                self.routes += len(x) * 8
                return plan, False, lambda y: y
            selected, packed = _compact(binding, hits, order, stamps, plan, n)
            self.kept += sum(packed[2][:6])
            self.routes += len(selected)

            def evaluate(_):
                return _sparse(
                    binding,
                    x,
                    gates,
                    old,
                    work[7 : 7 + n],
                    selected,
                    packed,
                    up,
                    down,
                    act,
                )

            return packed, True, evaluate
        plan, hits, count = _filter(binding, x, stamps, old, order, plan)
        self.hits += count
        self.routes += len(x) * 8 if count != len(x) else 0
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
    def __init__(self, runner, *, compact=False):
        self.compact = compact
        self.ids = None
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
        n = ids.size(1)
        if self.compact and self.bank:
            length = self.ids.size(1)
            # This low-cost rejection can only turn reuse off. It never
            # authorizes replay. Every candidate is checked word by word.
            slack = max(n, length) // 256 if max(n, length) >= 8192 else 0
            common = max(n, length) - slack
            if min(n, length) < common or not torch.equal(
                ids[:, :common], self.ids[:, :common]
            ):
                yield
                self.counts.append(
                    _Counts(n * 40, 0, 0, 0, self.size, n * 8 * 40, True)
                )
                return
        call = _Call(self.experts, self.bank, n, compact=self.compact)
        token = front._ROW_CACHE.set(call)
        try:
            yield
            if call.layers != 40 or (not self.bank and len(call.next) != 40):
                raise RuntimeError("Incomplete expert prefill")
            if not self.bank:
                if self.compact:
                    self.ids = ids.clone()
                self.bank = call.next
                self.size = sum(t.nbytes for row in self.bank for t in row) + (
                    self.ids.nbytes if self.compact else 0
                )
            self.counts.append(
                _Counts(
                    call.n * 40, call.hits, call.jobs, call.kept, self.size, call.routes
                )
            )
        finally:
            front._ROW_CACHE.reset(token)


@contextmanager
def scope(runner, *, compact=False):
    """Within one trusted group of requests, keep the first prefill's expert rows."""
    from .prefill_graph import _validate_owner

    _validate_owner(runner)
    if runner._expert_rows is not None or runner._prefill_graphs:
        raise RuntimeError(
            "Use an idle decoder without prefill graphs or another row cache"
        )
    if type(compact) is not bool:
        raise ValueError("Use a boolean for compact rows")
    session = _Session(runner, compact=compact)
    runner._expert_rows = session
    try:
        yield session.counts
    finally:
        runner._expert_rows = None
        session.bank.clear()
        session.ids = None
