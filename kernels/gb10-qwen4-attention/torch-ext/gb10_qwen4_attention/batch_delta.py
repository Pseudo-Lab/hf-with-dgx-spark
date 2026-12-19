"""Deferred FP32 DeltaNet updates for independent, private GB10 cache slots.

A CUDA graph reads one device word on every step. Its low bits encode the
number of pending updates. The next bit requests a full write. Capacity is
4, 8 or 16 and never exceeds the warp count in these kernels.
The control word and every state in the plan have the same owner and stream.
"""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

from . import decay, membership
from .checks import qualified
from .runtime import supported, tensor

_config = ContextVar("gb10_batch_delta", default=None)


def _striped(period, warps, vector, pack_exponents):
    return (
        type(period) is int
        and period == 8
        and type(warps) is int
        and warps == 4
        and vector is True
        and pack_exponents is True
    )


@contextmanager
def rust_batch_state(*, period, warps, vector=False, pack_exponents=False):
    """Select a write period and size before building an independent batch.

    A period of one always writes the full state. With longer periods the
    batch must finish pending updates before inspecting or replacing slots.
    With vector=True the first eight updates change the physical order of
    the private state until finish(). The default 16-warp layout uses one
    CTA per head. With exponent packing and four warps, each of four CTAs
    owns 32 distinct columns of that head in both physical layouts.
    Optionally pack exponent ranges within that private order. A group
    that cannot be represented exactly keeps all original FP32 words.
    The counter covers graph capture only, not warmup or replays.
    """
    striped = _striped(period, warps, vector, pack_exponents)
    if (
        type(period) is not int
        or not 1 <= period <= 16
        or (period > 4 and warps != 16 and not striped)
    ):
        raise ValueError(
            "Use 16 warps for long periods or the four-warp eight-step packed state"
        )
    if type(warps) is not int or warps not in (4, 8, 16):
        raise ValueError("Expected 4, 8 or 16 warps per block")
    if type(vector) is not bool or (
        vector and (period, warps) != (8, 16) and not striped
    ):
        raise ValueError("Vector state needs eight steps and a supported warp count")
    if type(pack_exponents) is not bool or (pack_exponents and not vector):
        raise ValueError("Exponent packing requires vector state")
    calls = Counter()
    flags = (True, True) if pack_exponents else (True,) if vector else ()
    token = _config.set((period, warps, calls, *flags))
    try:
        yield calls
    finally:
        _config.reset(token)


def plan(device):
    options = _config.get()
    if options is None:
        return None
    period, warps, calls, *flags = options
    if not qualified("batch_delta", device, (warps, _limit(period), *flags)):
        raise RuntimeError("Batch state kernel did not reproduce FP32 updates on GB10")
    return _Plan(
        device, period, warps, calls, vector=bool(flags), pack_exponents=len(flags) == 2
    )


@triton.jit
def _finish(State, Records, SLOTS: tl.constexpr, N: tl.constexpr):
    idx = tl.program_id(0)
    slot = tl.program_id(1)
    head = slot * 32 + idx // 16
    row = (idx % 16) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)
    pos = (head * 128 + row[:, None]) * 128 + col[None, :]
    state = tl.load(State + pos)
    for i in tl.static_range(N):
        record = Records + (i * SLOTS * 32 + head) * 260
        key = tl.load(record + row)
        delta = tl.load(record + 128 + col)
        scale = tl.load(record + 256)
        state = state * scale + key[:, None] * delta[None, :]
    tl.store(State + pos, state)


def _flush(state, records, depth):
    if not depth:
        return
    n = len(state)
    _finish[(512, n)](state, records, n, depth, num_warps=4, enable_fp_fusion=False)


def _limit(period):
    return 4 if period <= 4 else 8 if period <= 8 else 16


class _Plan:
    """Exactly one plan for every layer and stripe in a single graph."""

    def __init__(
        self, device, period, warps, calls, *, vector=False, pack_exponents=False
    ):
        striped = _striped(period, warps, vector, pack_exponents)
        if type(vector) is not bool or (
            vector and (period, warps) != (8, 16) and not striped
        ):
            raise ValueError("Invalid vector state plan")
        if type(pack_exponents) is not bool or (pack_exponents and not vector):
            raise ValueError("Exponent packing requires vector state")
        self.pack_exponents = pack_exponents
        self.vector = vector
        self.packed = False
        self.period = period
        self.warps = warps
        self.calls = calls
        functions = membership._loaded(device)
        if functions is None:
            raise RuntimeError("Missing attention kernels")
        self.limit = _limit(period)
        if (self.limit > warps and not striped) or not (1 <= period <= self.limit):
            raise ValueError("Invalid staging depth")
        self.name = f"batch_delta{warps}" + (
            f"_l{self.limit}" if self.limit > 4 else ""
        )
        if pack_exponents:
            self.name = f"batch_delta{warps}_e8"
            suffix = "_w4" if striped else ""
            self.restore = functions["batch_delta_restore_e8" + suffix]
            self.pack = functions["batch_delta_pack_e8" + suffix]
        elif vector:
            self.name = "batch_delta16_v8"
            self.restore = functions["batch_delta_restore"]
        self.fn = functions[self.name]
        self.command = torch.full((1,), self.limit, dtype=torch.int32, device=device)
        self.depth = 0
        self.buffers = []
        self.mode = self.limit

    def bind(self, state):
        n = len(state)
        if not (
            2 <= n <= 8
            and supported(state)
            and (not self.vector or state.data_ptr() % 16 == 0)
            and tensor(state, self.command.device, torch.float32, (n, 32, 128, 128))
        ):
            raise ValueError("Expected 2..8 contiguous FP32 states")
        records = state.new_empty(self.limit - 1, n, 32, 260)
        self.buffers.append((state, records))
        return _Stripe(self, state, records)

    @property
    def nbytes(self):
        return self.command.nbytes + sum(v.nbytes for _, v in self.buffers)

    def replay(self, graph):
        end = self.depth + 1 == self.period
        mode = self.depth + self.limit * end + self.packed * 2 * self.limit
        if self.mode != mode:
            self.command.fill_(mode)
            self.mode = mode
        graph.replay()
        if self.vector and end:
            self.packed = True
        self.depth = 0 if end else self.depth + 1

    def _restore(self, state, records):
        payload = (state, records) if self.pack_exponents else (state,)
        membership._launch(self.restore, 32, 512, *payload, rows=len(state))

    def finish(self):
        # No release, inspection, compaction or refill can expose the private
        # layout. Restore even a complete period with no pending records.
        if self.packed:
            for state, records in self.buffers:
                self._restore(state, records)
            self.packed = False
        # Commit *all* stripes together, even when only one slot is released.
        if self.depth:
            for state, records in self.buffers:
                _flush(state, records, self.depth)
            self.depth = 0
        if self.mode != self.limit:
            self.command.fill_(self.limit)
            self.mode = self.limit


class _Stripe:
    def __init__(self, owner, state, records):
        self.owner = owner
        self.state = state
        self.records = records

    def launch(self, x, ab, state, out, coefficients, sigmoid):
        device = x.device
        n = len(state)
        lookup, keys = coefficients
        plan = self.owner
        if not (
            state is self.state
            and (not plan.vector or state.data_ptr() % 16 == 0)
            and supported(x)
            and x.data_ptr() % 8 == 0
            and tensor(state, device, torch.float32, (n, 32, 128, 128))
            and tensor(x, device, torch.bfloat16, (n, 1, 8192))
            and tensor(ab, device, torch.bfloat16, (n, 2, 32))
            and tensor(out, device, torch.bfloat16, (n, 32, 128))
            and tensor(lookup, device, torch.float32, (13056, 32))
            and tensor(keys, device, torch.int32, (65536,))
            and keys is decay._codes(device)[2]
            and tensor(sigmoid, device, torch.bfloat16, (65536,))
            and tensor(
                self.records, device, torch.float32, (plan.limit - 1, n, 32, 260)
            )
            and tensor(plan.command, device, torch.int32, (1,))
        ):
            raise ValueError("Malformed private DeltaNet arguments")
        if torch.cuda.is_current_stream_capturing():
            plan.calls[plan.name] += 1
        membership._launch(
            plan.fn,
            512 // plan.warps,
            32 * plan.warps,
            x,
            ab,
            state,
            out,
            self.records,
            lookup,
            keys,
            sigmoid,
            plan.command,
            rows=n,
        )


def check(device, generator, setting):
    """One-time independent update and materialization probes on private data."""
    from . import tables, window

    def bf(*shape):
        return torch.randn(
            shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    if membership._loaded(device) is None:
        return False
    coeff = decay._make(bf(32), bf(32))
    if coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    state = torch.randn((2, 32, 128, 128), device=device, generator=generator)
    if not supported(state):
        return False
    warps, limit, *flags = setting
    vector = bool(flags)
    plan = _Plan(
        device, limit, warps, Counter(), vector=vector, pack_exponents=len(flags) == 2
    )
    op = plan.bind(state)
    if plan.pack_exponents:
        # Exercise literal and compressed windows before first capture.
        # Use integers for the entire check, including noncanonical NaNs.
        test = state.clone()
        words = test.view(torch.int32)
        words[0].random_(-(2**31), 2**31 - 1, generator=generator)
        words[1, 0].fill_(-(2**31))
        words[1, 0, :, ::2] = 1
        words[1, 1].fill_(0x7F800001)
        words[1, 1, :, ::2] = -8388608
        saved = words.clone()
        membership._launch(plan.pack, 32, 512, test, op.records, rows=len(test))
        plan._restore(test, op.records)
        if not torch.equal(saved, words):
            return False
    full = state.clone()
    for step in range(limit * (2 if vector else 1)):
        depth = step % limit
        x, ab = bf(2, 1, 8192), bf(2, 2, 32)
        x[0, :, :128] = -0.0
        y = bf(2, 32, 128)
        expected = torch.empty_like(y)
        window._batch_advance[(256, 2)](
            x, ab, full, expected, *coeff, sigmoid, num_warps=1, enable_fp_fusion=False
        )
        mode = depth if depth < limit - 1 else 2 * limit - 1
        plan.command.fill_(mode + (2 * limit if step >= limit else 0))
        op.launch(x, ab, state, y, coeff, sigmoid)
        if not torch.equal(y.view(torch.int16), expected.view(torch.int16)):
            return False
        temp = state.clone()
        if vector and step >= limit - 1:
            plan._restore(temp, op.records)
        if depth < limit - 1:
            _flush(temp, op.records, depth + 1)
        if not torch.equal(temp.view(torch.int32), full.view(torch.int32)):
            return False
    return True
