"""FP32 rank-one factors for deferred Qwen4 verification on GB10."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import pairwise

import torch

from . import decay, membership
from .checks import qualified
from .runtime import supported, tensor

_plan = ContextVar("gb10_verify_window", default=None)


@contextmanager
def rust_window(enabled=True):
    """Select the CUDA Rust recurrence while constructing verification graphs.

    Counts launches during preparation and capture. A previously captured
    graph retains its choice, including after leaving this context. Short
    non-deferred windows and independent batches retain their original path.
    """
    if type(enabled) is not bool:
        raise TypeError("enabled must be bool")
    calls = Counter()
    token = _plan.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _plan.reset(token)


def _launch(fns, x, ab, state, out, records, table, keys, sigmoid, *, stem=0):
    n = len(x)
    width = 16 if n == 16 else 8
    name = "verify_leaves" if stem else f"verify{width}"
    membership._launch(
        fns[name],
        512 // width,
        32 * width,
        x,
        ab,
        state,
        out,
        records,
        table,
        keys,
        sigmoid,
        control=n | (stem << 32),
    )
    return name


def _binding(x, coefficients, sigmoid):
    device = x.device
    table, keys = coefficients
    if not (
        supported(x)
        and x.data_ptr() % 8 == 0
        and tensor(table, device, torch.float32, (13056, 32))
        and tensor(keys, device, torch.int32, (65536,))
        and tensor(sigmoid, device, torch.bfloat16, (65536,))
        and keys is decay._codes(device)[2]
    ):
        return None
    fns = membership._loaded(device)
    if fns is None or not qualified("rust_window", device):
        return None
    return fns


def _prepare_carry(filtered, coefficients, sigmoid):
    # Check before the convolution can change its live history.
    calls = _plan.get()
    if calls is None:
        raise RuntimeError("Linked state needs rust_window during graph construction")
    fns = _binding(filtered, coefficients, sigmoid)
    if fns is None or not qualified("carry_window", filtered.device):
        raise RuntimeError("Unavailable exact 16-step checkpoint")
    return fns, calls


def _carry(fns, x, ab, state, out, records, table, keys, sigmoid):
    following = torch.empty_like(state)
    membership._launch(
        fns["carry16"],
        128,
        128,
        x,
        ab,
        state,
        out,
        records,
        table,
        keys,
        sigmoid,
        following,
    )
    return following


def advance(x, ab, state, out, records, coefficients, sigmoid, *, buffer=None, stem=0):
    # Called only inside window.advance, after all private shapes have been
    # checked and after the fresh filtered, output and record allocations.
    calls = _plan.get()
    flex = type(buffer) is _Flexible
    if calls is None or not ((2 if flex else 3) <= len(x) <= 8 or len(x) == 16):
        return False
    device = x.device
    table, keys = coefficients
    fns = _binding(x, coefficients, sigmoid)
    if fns is None:
        return False
    if stem and flex:
        if not qualified("buffered_leaves", device):
            return False
        name = _deferred(
            fns, x, ab, state, out, table, keys, sigmoid, buffer, stem=stem
        )
    elif stem:
        if buffer is not None or not qualified("leaf_window", device):
            return False
        name = _launch(fns, x, ab, state, out, records, table, keys, sigmoid, stem=stem)
    elif buffer is not None:
        if not qualified("flex_window" if flex else "defer_window", device):
            return False
        name = _deferred(fns, x, ab, state, out, table, keys, sigmoid, buffer)
    else:
        name = _launch(fns, x, ab, state, out, records, table, keys, sigmoid)
    calls[name] += 1
    return True


def check_leaves(device, generator):
    """Every child must match a separate continuation of the exact parent."""
    from . import tables

    def bf(*shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    fns = membership._loaded(device)
    coeff = decay._make(bf(32), bf(32))
    if fns is None or coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    x, ab = bf(8, 1, 8192), bf(8, 2, 32)
    state = torch.randn((1, 32, 128, 128), device=device, generator=generator)
    previous = state.clone()
    out = x.new_empty(8, 32, 128)
    records = state.new_empty(8, 32, 260)
    for stem in (2, 6):
        _launch(fns, x, ab, state, out, records, *coeff, sigmoid, stem=stem)
        for i in range(stem, len(x)):
            a = torch.cat((x[:stem], x[i : i + 1]))
            b = torch.cat((ab[:stem], ab[i : i + 1]))
            expected = torch.empty_like(out[: stem + 1])
            ref = torch.empty_like(records[: stem + 1])
            _launch(fns, a, b, state, expected, ref, *coeff, sigmoid)
            for actual, want, dtype in (
                (out, expected, torch.int16),
                (records[..., :257], ref[..., :257], torch.int32),
            ):
                if not torch.equal(
                    torch.cat((actual[:stem], actual[i : i + 1])).view(dtype),
                    want.view(dtype),
                ):
                    return False
    return torch.equal(state.view(torch.int32), previous.view(torch.int32))


def check(device, generator, *, carry=False):
    from . import tables, window

    def bf(*shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    fns = membership._loaded(device)
    coeff = decay._make(bf(32), bf(32))
    if fns is None or coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    for n in (16,) if carry else (3, 8, 16):
        x, ab = bf(n, 1, 8192), bf(n, 2, 32)
        x[:, :, :128] = -0.0
        state = torch.randn((1, 32, 128, 128), device=device, generator=generator)
        out = x.new_empty(n, 32, 128)
        records = state.new_empty(n, 32, 260)
        expected, ref = torch.empty_like(out), torch.empty_like(records)
        window._advance[(256,)](
            x,
            ab,
            state,
            expected,
            ref,
            *coeff,
            sigmoid,
            16,
            n,
            True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        if carry:
            state_copy = state.clone()
            final = _carry(fns, x, ab, state, out, records, *coeff, sigmoid)
            if not torch.equal(state_copy.view(torch.int32), state.view(torch.int32)):
                return False
            window.commit(state_copy, ref, n)
            if not torch.equal(final.view(torch.int32), state_copy.view(torch.int32)):
                return False
        else:
            _launch(fns, x, ab, state, out, records, *coeff, sigmoid)
        if not (
            torch.equal(out.view(torch.int16), expected.view(torch.int16))
            and torch.equal(
                records[:, :, :257].view(torch.int32), ref[:, :, :257].view(torch.int32)
            )
        ):
            return False
    return True


class _Pending:
    """Private DeltaNet factor buffers for one fixed-width cohort slot.

    A replay reads an immutable command for all 30 layers. On acceptance
    only the prefix length changes. Rollover materializes the previous
    bank on the next verification before any new candidates are read.
    """

    def __init__(self, states, width, limit):
        if (
            type(width) is not int
            or width not in (4, 8)
            or type(limit) is not int
            or limit not in (8, 12, 16)
            or not states
            or not isinstance(states[0], torch.Tensor)
        ):
            raise ValueError("Expected 4 or 8 positions and a limit of 8, 12 or 16")
        device = states[0].device
        if not all(
            tensor(x, device, torch.float32, (1, 32, 128, 128)) and supported(x)
            for x in states
        ):
            raise ValueError("Expected private contiguous FP32 state tensors on GB10")
        ptrs = sorted(v.data_ptr() for v in states)
        if any(b < a + states[0].nbytes for a, b in pairwise(ptrs)):
            raise ValueError("Each layer needs its own non-overlapping state")
        self.width, self.limit = width, limit
        self.command = torch.zeros(1, device=device, dtype=torch.int32)
        self.used = self.bank = 0
        self._planes = planes = states[0].new_zeros((len(states), 2, 16, 32, 260))
        self.buffers = {
            s.data_ptr(): (s, p) for s, p in zip(states, planes, strict=True)
        }

    def reset(self):
        self.used = self.bank = 0
        self.command.zero_()

    def accept(self, take):
        if type(take) is not int or not 1 <= take <= self.width:
            raise ValueError("Expected a nonempty accepted prefix")
        if self.used + self.width > self.limit:
            self.bank ^= 1
            self.used = 0
        self.used += take
        flush = self.used + self.width > self.limit
        self.command.fill_(self.used | (self.bank << 5) | (int(flush) << 6))

    def finish(self):
        from . import window

        if self.used:
            for state, records in self.buffers.values():
                window.commit(state, records[self.bank], self.used)
            self.reset()


class _Flexible(_Pending):
    """One private stream, varying two through eight or sixteen candidates.

    At most one verification may be in flight on the owning CUDA stream.
    Only accept() advances the logical bank. A long block gets a fresh bank
    when a pending prefix would overflow. The watermark triggers rollover
    between blocks and never limits the width of a single valid block.
    """

    def __init__(self, states, limit):
        super().__init__(states, 8, limit)
        self.width = 0

    def reset(self):
        self.width = 0
        super().reset()

    def begin(self, n):
        if self.width:
            raise RuntimeError("Uncommitted verification")
        if type(n) is not int or not (2 <= n <= 8 or n == 16):
            raise ValueError("Invalid verifier width")
        self.width = n
        self.roll = bool(self.used and self.used + n > self.limit)
        if self.used:
            self.command.fill_(self.used | self.bank << 5 | int(self.roll) << 6)

    def accept(self, take):
        if type(take) is not int or not 1 <= take <= self.width:
            raise ValueError("Expected a nonempty accepted prefix")
        if self.roll:
            self.bank ^= 1
            self.used = 0
        self.used += take
        self.width = 0

    def accept_leaf(self, take, stem):
        """Only one of the two final physical rows enters the logical bank."""
        if (
            type(take) is not int
            or type(stem) is not int
            or not 1 <= stem <= 6
            or self.width != stem + 2
            or not 1 <= take <= self.width
        ):
            raise ValueError("Expected a prefix or one of the two final leaves")
        if take == self.width:
            # A rolling verification wrote fresh rows at offset zero of
            # the other bank. The live bank is unchanged until accept().
            bank = self.bank ^ int(self.roll)
            j = (0 if self.roll else self.used) + stem
            self._planes[:, bank, j].copy_(self._planes[:, bank, j + 1])
        self.accept(min(take, stem + 1))

    def finish(self):
        if self.width:
            raise RuntimeError("Uncommitted verification")
        super().finish()


def _deferred(fns, x, ab, state, out, table, keys, sigmoid, buffer, *, stem=0):
    n = len(x)
    flex = type(buffer) is _Flexible
    if not (
        (
            (flex and (2 <= n <= 8 or n == 16))
            or (type(buffer) is _Pending and n == buffer.width)
        )
        and state.data_ptr() in buffer.buffers
    ):
        raise ValueError("Unregistered verification width or state")
    _, records = buffer.buffers[state.data_ptr()]
    if type(stem) is not int or (stem and not (flex and 3 <= n <= 8 and stem == n - 2)):
        raise ValueError("Expected a private two-leaf bank")
    name = "defer_leaves" if stem else "defer_flex" if flex else f"defer{n}"
    warps = 4
    membership._launch(
        fns[name],
        512 // warps,
        32 * warps,
        x,
        ab,
        state,
        out,
        records,
        table,
        keys,
        sigmoid,
        buffer.command,
        control=n | (stem << 32),
    )
    return name


def check_deferred(device, generator):
    """Exercise both bank transitions and a partial finish before capture."""
    from . import tables, window

    def bf(*shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    fns = membership._loaded(device)
    coeff = decay._make(bf(32), bf(32))
    if fns is None or coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    for n in (4, 8):
        initial = torch.randn(1, 32, 128, 128, device=device, generator=generator)
        base = initial.clone()
        buf = _Pending((initial,), n, 12)
        expected = bf(n, 32, 128)
        got = torch.empty_like(expected)
        ref = base.new_empty(n, 32, 260)
        for take in (n, 1, n, n, 1, n, n):
            x, ab = bf(n, 1, 8192), bf(n, 2, 32)
            x[:, :, :128] = -0.0
            _launch(fns, x, ab, base, expected, ref, *coeff, sigmoid)
            _deferred(fns, x, ab, initial, got, *coeff, sigmoid, buf)
            if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
                return False
            buf.accept(take)
            window.commit(base, ref, take)
        buf.finish()
        if not torch.equal(base.view(torch.int32), initial.view(torch.int32)):
            return False
    return True


def check_flexible(device, generator):
    """Exercise short and long captured widths with one state and history."""
    from . import tables, window

    def bf(*shape):
        return torch.randn(
            shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    fns = membership._loaded(device)
    coeff = decay._make(bf(32), bf(32))
    if fns is None or coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    state = torch.randn(1, 32, 128, 128, device=device, generator=generator)
    base = state.clone()
    buf = _Flexible((state,), 12)
    for n, take in (
        (2, 1),
        (7, 4),
        (3, 1),
        (6, 6),
        (5, 3),
        (8, 8),
        (4, 1),
        (16, 16),
        (2, 2),
    ):
        x, ab = bf(n, 1, 8192), bf(n, 2, 32)
        x[:, :, :128] = -0.0
        expected = bf(n, 32, 128)
        got = torch.empty_like(expected)
        ref = state.new_empty(n, 32, 260)
        window._advance[(256,)](
            x,
            ab,
            base,
            expected,
            ref,
            *coeff,
            sigmoid,
            16,
            n,
            True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        buf.begin(n)
        _deferred(fns, x, ab, state, got, *coeff, sigmoid, buf)
        if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
            return False
        buf.accept(take)
        window.commit(base, ref, take)
    buf.finish()
    return torch.equal(base.view(torch.int32), state.view(torch.int32))


def check_buffered_leaves(device, generator):
    """Reject mixed-bank or sibling contamination before graph capture."""
    from . import tables, window

    def bf(*shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    fns = membership._loaded(device)
    coeff = decay._make(bf(32), bf(32))
    if fns is None or coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    live = torch.randn((1, 32, 128, 128), device=device, generator=generator)
    base = live.clone()
    buf = _Flexible((live,), 8)
    for n, physical in ((3, 3), (4, 3), (6, 2), (5, 5), (8, 7), (3, 3)):
        stem = n - 2
        x, ab = bf(n, 1, 8192), bf(n, 2, 32)
        x[:, :, :128] = -0.0
        got = bf(n, 32, 128)
        buf.begin(n)
        _deferred(fns, x, ab, live, got, *coeff, sigmoid, buf, stem=stem)
        bank = buf.bank ^ int(buf.roll)
        start = 0 if buf.roll else buf.used
        records = buf.buffers[live.data_ptr()][1][bank, start : start + n]
        path = None
        for i in (stem, stem + 1):

            def select(t, i=i, stem=stem):
                return torch.cat((t[:stem], t[i : i + 1]))

            expected = torch.empty_like(got[: stem + 1])
            ref = base.new_empty(stem + 1, 32, 260)
            _launch(fns, select(x), select(ab), base, expected, ref, *coeff, sigmoid)
            if not (
                torch.equal(select(got).view(torch.int16), expected.view(torch.int16))
                and torch.equal(
                    select(records)[..., :257].view(torch.int32),
                    ref[..., :257].view(torch.int32),
                )
            ):
                return False
            if i == (stem + 1 if physical == n else stem):
                path = ref
        buf.accept_leaf(physical, stem)
        window.commit(base, path, min(physical, n - 1))
    buf.finish()
    return torch.equal(live.view(torch.int32), base.view(torch.int32))
