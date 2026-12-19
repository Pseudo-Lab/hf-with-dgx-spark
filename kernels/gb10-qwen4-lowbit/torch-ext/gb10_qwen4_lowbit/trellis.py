"""16-state W2/W3 trellis codes for the Qwen 4 experts and n-gram table.

The expensive part runs only during conversion. Ordinary paths begin in
state zero. Circular expert paths start in their terminal state. Each new b-bit symbol moves into the low bits of the next
state and the oldest b bits leave the four-bit history. For prefill and
decode only the current and two previous symbols are needed.
"""

from functools import cache

import torch
import triton
import triton.language as tl

from . import panel_fit, survivor
from .embedding import PackedEmbedding
from .packing import Packed, _columns
from .tc_books import BOOKS


def _lanes(x):
    # A 128-column panel contains four independent paths, 16 pairs each.
    return x.reshape(-1, 16, 4, 2).transpose(1, 2).reshape(-1, 32).contiguous()


def _rows(x):
    return x.reshape(-1, 4, 16, 2).transpose(1, 2).reshape(-1, 128).contiguous()


@triton.jit
def _advance_step(
    x,
    F,
    S,
    n,
    i,
    cost,
    dictionary,
    previous,
    B: tl.constexpr,
    R: tl.constexpr,
    J: tl.constexpr,
    N: tl.constexpr,
    WTD: tl.constexpr,
):
    D: tl.constexpr = 1 << B
    if WTD:
        f = tl.load(S + (n // 4) * (N // J) + i // J).to(tl.float32)
        a = tl.load(F + n * N + i).to(tl.float32)
    else:
        f = tl.load(S + n).to(tl.float32)
        a = tl.full((R,), 1.0, tl.float32)
    best = tl.full((R, 16), float("inf"), tl.float32)
    digit = tl.full((R, 16), 0, tl.int32)
    for j in tl.static_range(D):
        v = tl.gather(cost, previous[j], axis=1)
        delta = x[:, None] - f[:, None] * dictionary[j][None, :]
        err = v + delta * delta * a[:, None]
        choose = err < best
        best = tl.minimum(err, best)
        digit = tl.where(choose, j, digit)
    return best, digit


@triton.jit
def _joint(
    W,
    F,
    S,
    Table,
    L,
    H,
    B: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    J: tl.constexpr,
    N: tl.constexpr,
    WTD: tl.constexpr,
    CYCLIC: tl.constexpr,
):
    D: tl.constexpr = 1 << B
    A: tl.constexpr = 16 // D
    n = tl.program_id(0) * R + tl.arange(0, R)
    t = tl.arange(0, 16)
    state = tl.broadcast_to(t[None, :], (R, 16))
    cost = tl.where(state == 0, 0.0, float("inf"))
    dictionary = ()
    previous = ()
    for j in tl.static_range(D):
        table = tl.load(Table + 16 * j + t).to(tl.float32)
        dictionary += (table,)
        previous += (state // D + j * A,)
    if CYCLIC:
        # Run an open search across the wrap point: last sixteen, then
        # first sixteen. Propagate each survivor's state at the boundary.
        # The best boundary becomes both ends of a second, closed path.
        tl.static_assert(WTD and N == 32)
        provisional = tl.full((R, 16), 0.0, tl.float32)
        for k in range(16):
            i = k + 16
            x = tl.load(W + n * N + i).to(tl.float32)
            provisional, _ = _advance_step(
                x, F, S, n, i, provisional, dictionary, previous, B, R, J, N, WTD
            )
        origin = state
        for i in range(16):
            x = tl.load(W + n * N + i).to(tl.float32)
            provisional, pred = _advance_step(
                x, F, S, n, i, provisional, dictionary, previous, B, R, J, N, WTD
            )
            origin = tl.gather(origin, state // D + pred * A, axis=1)
        winner = tl.argmin(provisional, axis=1)
        seed = tl.gather(
            origin, tl.broadcast_to(winner[:, None], (R, 16)).to(tl.int32), axis=1
        )
        cost = tl.where(state == seed, 0.0, float("inf"))
    # Each word stores a predecessor for this state for the last C steps.
    archive = ()
    for c in tl.static_range(N // C):
        history = tl.full((R, 16), 0, tl.int32)
        for k in range(C):
            i = c * C + k
            x = tl.load(W + n * N + i).to(tl.float32)
            best, digit = _advance_step(
                x, F, S, n, i, cost, dictionary, previous, B, R, J, N, WTD
            )
            history = (history << B) | digit
            cost = best
        archive += (history,)
    if CYCLIC:
        last = seed
    else:
        end = tl.argmin(cost, axis=1)
        last = tl.broadcast_to(end[:, None], (R, 16)).to(tl.int32)
    for c in tl.static_range(N // C):
        memo = archive[N // C - 1 - c]
        out = tl.full((R, 16), 0, tl.int32)
        for k in range(C):
            val = tl.gather(memo, last, axis=1)
            h = (val >> (k * B)) & (D - 1)
            out = (out << B) | (last & (D - 1))
            last = (last >> B) + (h * A)
        for j in tl.static_range(C // 8):
            word = out >> (j * 8 * B)
            offset = n * (N // 8) + (N // C - 1 - c) * (C // 8) + j
            if B == 2:
                tl.store(L + offset, tl.max(word, 1))
            else:
                low = tl.full((R, 16), 0, tl.int32)
                high = tl.full((R, 16), 0, tl.int32)
                for s in tl.static_range(8):
                    z = word >> (3 * s)
                    low = low | ((z & 3) << (2 * s))
                    high = high | (((z >> 2) & 1) << s)
                tl.store(L + offset, tl.max(low, 1))
                tl.store(H + offset, tl.max(high, 1))


def encode(x, scale, book, bits, weights=None, group=128, *, cyclic=False):
    """Viterbi with 32-symbol expert paths or a 128-symbol PLE row."""
    n, m = x.shape
    embedding = weights is None
    if (
        type(cyclic) is not bool
        or (cyclic and embedding)
        or bits not in BOOKS
        or n % 2
        or n * m >= 2**31
        or m != (128 if embedding else 32)
        or group not in (64, 128)
        or (not embedding and n % 4)
        or not x.is_contiguous()
        or x.is_neg()
        or not x.is_cuda
        or x.dtype not in (torch.float32, torch.bfloat16)
        or not _vector(book, 16 << bits, x.device)
        or not _vector(scale, n if embedding else n * 32 // group, x.device)
        or (
            not embedding
            and (
                weights.shape != x.shape
                or not weights.is_contiguous()
                or weights.is_neg()
                or weights.dtype != torch.float32
                or weights.device != x.device
            )
        )
    ):
        raise ValueError("Unexpected trellis encoder layout")
    if n:
        result = survivor._try_encode(x, scale, book, bits, weights, group, cyclic)
        if result is not None:
            return result
    low = x.new_empty((n, m // 8), dtype=torch.int16)
    high = x.new_empty((n, m // 8) if bits == 3 else (0,), dtype=torch.uint8)
    if n:
        _joint[(n // 2,)](
            x,
            weights,
            scale,
            book,
            low,
            high,
            bits,
            2,
            16 if bits == 2 else 8,
            group // 4,
            m,
            not embedding,
            cyclic,
            num_warps=1,
            enable_fp_fusion=False,
            num_stages=1,
        )
    return low, high


def _vector(t, n, device):
    return (
        t.device == device
        and t.numel() == n
        and t.dtype == torch.float16
        and t.is_contiguous()
        and not t.is_neg()
    )


def _unpack(low, high, bits):
    lanes = torch.arange(8, device=low.device, dtype=torch.int32)
    q = (low.int()[..., None] >> (2 * lanes)) & 3
    if bits == 3:
        q = q | (((high.int()[..., None] >> lanes) & 1) << 2)
    return q.flatten(-2)


def _decode(q, book, bits, *, cyclic=False):
    p = torch.cat((q[:, -2:], q), 1) if cyclic else torch.nn.functional.pad(q, (2, 0))
    prev = (p[:, 1:-1] | (p[:, :-2] << bits)) & 15
    return book[(prev << bits) | q].float()


def _fit(x, col, importance, group, scale, book, bits, steps=2, *, cyclic=False):
    """Two paths per input, one panel-level choice before row RMS adjustment.

    The best error chooses a whole set of linked paths. Each alternating
    update tests both scales *after* FP16 storage and BF16 decoding. PLE
    rows use uniform weights. Experts use the fixed analytic channel prior.
    """
    # Aligned 128-element panels. Every candidate updates all four paths together.
    table = col is None
    source = x.float()
    if table:
        z = x
        encoded_weight = None
    else:
        z = _lanes(source / col)
        encoded_weight = _lanes((importance * col).square().expand_as(x))
    target = source if table else source * importance
    reference = target.view(-1, 128).square().sum(-1)
    best = None
    for _ in range(steps):
        lo, hi = encode(z, scale, book, bits, encoded_weight, group, cyclic=cyclic)
        fit_step = panel_fit._run(
            x, col, importance, group, book, bits, (lo, hi, scale), cyclic, rank=False
        )
        if fit_step is not None:
            scale, error, power = fit_step
        else:
            symbols = _unpack(lo, hi, bits)
            decoded = _decode(symbols, book, bits, cyclic=cyclic)
            if not table:
                decoded = _rows(decoded).reshape_as(x)
            multiplier = decoded if table else (decoded * col) * importance
            a = (target * multiplier).view(-1, group).sum(-1)
            b = multiplier.square().view(-1, group).sum(-1)
            fit = torch.where(b > 0, a / b, scale.float()).clamp(0, 65504).half()

            def test(s, decoded=decoded):
                y = (decoded.view(-1, group) * s.float()[:, None]).reshape_as(x)
                stored = y.bfloat16().float() if table else (y * col).bfloat16().float()
                d = stored if table else stored * importance
                return (target - d).view(-1, group).square().sum(-1), d.view(
                    -1, group
                ).square().sum(-1)

            old, energy = test(scale)
            new, updated = test(fit)
            keep = new < old
            scale = torch.where(keep, fit, scale)
            error = torch.minimum(old, new).reshape(-1, 128 // group).sum(-1)
            power = torch.where(keep, updated, energy).reshape(-1, 128 // group).sum(-1)
        if best is None:
            best = error
            best_scale = scale
            best_lo, best_hi = lo, hi
            predicted = power
        else:
            move = error < best
            best = torch.minimum(error, best)
            best_scale = torch.where(
                move.repeat_interleave(128 // group), scale, best_scale
            )
            predicted = torch.where(move, power, predicted)
            select = move if table else move.repeat_interleave(4)
            best_lo = torch.where(select[:, None], lo, best_lo)
            if bits == 3:
                best_hi = torch.where(select[:, None], hi, best_hi)
    panel = x.shape[-1] // 128
    target_energy = reference.view(-1, panel).sum(-1)
    actual_energy = predicted.view(-1, panel).sum(-1)
    ratio = torch.where(
        actual_energy > 0, (target_energy / actual_energy).sqrt(), 1.0
    ).clamp(0.875, 1.125)
    return best_lo, best_hi, best_scale, ratio


def _balanced(scale, ratio):
    # Commit to one correction for W2, W3, experts and PLE. The gain
    # is computed from weights alone, with no task or activation data.
    factor = 1.0 + 0.5 * (ratio.half().float() - 1.0)
    s = scale.view(len(factor), -1).float() * factor[:, None]
    return s.clamp_max(65504).half().reshape_as(scale)


def _panel_error(x, col, prior, group, book, bits, codes, *, cyclic=False):
    """Score exactly the stored scale, decoded BF16 and every linked path."""
    rank = panel_fit._run(x, col, prior, group, book, bits, codes, cyclic, rank=True)
    if rank is not None:
        return rank
    lo, hi, scale = codes
    y = _decode(_unpack(lo, hi, bits), book, bits, cyclic=cyclic)
    if col is not None:
        y = _rows(y)
    y = (y.view(-1, group) * scale.float()[:, None]).reshape_as(x)
    if col is not None:
        y = y * col
    delta = x.float() - y.bfloat16().float()
    if prior is not None:
        delta = delta * prior
    return delta.view(-1, 128).square().sum(-1)


def _choose(x, col, prior, group, initial, book, bits, *, signed_scales, cyclic=False):
    """Keep the original quantizer among the choices, including RMS correction.

    Reflection uses the same positive Viterbi solver on -x. The sign
    travels in the existing FP16 scale. Wider starts are only used for
    expert matrices. Selection is by whole, independently decodable
    128-value panel. No scale or symbol changes after the comparison.
    """

    def candidate(target, scale, negative):
        lo, hi, s, ratio = _fit(
            target, col, prior, group, scale, book, bits, cyclic=cyclic
        )
        final = _balanced(s, ratio)
        return lo, hi, (-final if negative else final)

    result = candidate(x, initial, False)
    if not signed_scales:
        return result

    def loss(record):
        return _panel_error(x, col, prior, group, book, bits, record, cyclic=cyclic)

    best = loss(result)
    reflected = -x
    # Use round-to-nearest FP16 after widening the original FP16 RMS.
    starts = (
        (initial,)
        if col is None
        else (initial, (initial.float() * 1.5).clamp_max(65504).half())
    )
    for i, scale in enumerate(starts):
        for neg in (True,) if i == 0 else (False, True):
            trial = candidate(reflected if neg else x, scale, neg)
            scores = loss(trial)
            take = scores < best
            best = torch.minimum(best, scores)
            rows = take if col is None else take.repeat_interleave(4)
            lo, hi, s = result
            lo = torch.where(rows[:, None], trial[0], lo)
            if bits == 3:
                hi = torch.where(rows[:, None], trial[1], hi)
            s = torch.where(take.repeat_interleave(128 // group), trial[2], s)
            result = lo, hi, s
    return result


def _book(bits, device):
    return torch.tensor(BOOKS[bits], device=device, dtype=torch.float16)


def _pairtable(tensor, b):
    i = torch.arange(16 << (2 * b), device=tensor.device)
    lo = i & ((1 << b) - 1)
    hi = (i >> b) & ((1 << b) - 1)
    pre = i >> (2 * b)
    a = (pre << b) + lo
    b2 = ((a & 15) << b) + hi
    return torch.stack((tensor[a], tensor[b2]), 1).contiguous()


def _rotate(q, b):
    if b == 2:
        return q
    even, odd = q.view(-1, 2).unbind(-1)
    return torch.stack(((even >> 1) | ((even & 1) << 2), odd), -1).view_as(q)


def _pairbook(old, b):
    idx = torch.arange(len(old), device=old.device)
    # Two packed symbols. The end of the previous pair gives the four state bits directly.
    cur = idx >> 4
    prev = idx & 15
    if b == 2:
        oldstate = ((prev & 3) << 2) | (prev >> 2)
    else:
        oldstate = ((prev & 1) << 3) | (prev >> 1)
    even = cur & ((1 << b) - 1)
    if b == 3:
        even = (even >> 2) | ((even & 3) << 1)
    index = (oldstate << (2 * b)) | (cur & ~((1 << b) - 1)) | even
    return old[index].contiguous()


class Expert(Packed):
    """Store each code once. The pair dictionary replaces the affine bias."""

    trellis = True

    def __init__(self, shape, bits, group, device, *, cyclic=False):
        if type(cyclic) is not bool or bits not in BOOKS or group not in (64, 128):
            raise ValueError("Expected W2/W3 groups of 64 or 128")
        super().__init__(shape, bits, group, device, compact=True)
        self.cyclic = cyclic
        self.scale = self.scale.view(torch.float16)
        self.bias = _pairbook(_pairtable(_book(bits, device), bits), bits)


@torch.no_grad()
def pack(
    weight,
    bits,
    group,
    prior,
    *,
    signed_scales=False,
    cyclic=False,
    closed_search=False,
):
    """Optionally refine signed W2/W3 paths on GB10 after fixing their FP16 scales."""
    if type(closed_search) is not bool or (
        closed_search and not (cyclic and signed_scales and group == 128)
    ):
        raise ValueError("Closed search requires signed cyclic experts with group 128")
    n, m, k = weight.shape
    if (
        type(signed_scales) is not bool
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.is_neg()
        or not weight.is_contiguous()
        or not bool(weight.abs().amax() <= 64)
        or prior.shape != (n, k)
        or prior.device != weight.device
        or not bool((prior.abs() <= 65536).all())
    ):
        raise ValueError(
            "Expected bounded BF16 expert matrices and finite channel weights"
        )
    out = Expert(weight.shape, bits, group, weight.device, cyclic=cyclic)
    book = _book(bits, weight.device)
    j = torch.arange(8, device=weight.device, dtype=torch.int32)
    for i in range(0, n, 8):
        sl = slice(i, i + 8)
        x = weight[sl]
        col = _columns(x, group, 3)
        z = x.float() / col[:, None].float()
        scale = z.reshape(-1, group).square().mean(-1).sqrt().half()
        low, high, scale = _choose(
            x,
            col.float()[:, None],
            prior[sl, None].float(),
            group,
            scale,
            book,
            bits,
            signed_scales=signed_scales,
            cyclic=cyclic,
        )
        # Rotate only even W3 symbols so bits 2..5 of the previous
        # pair expose the entire state to each independent warp lane.
        symbols = _unpack(low, high, bits)
        if closed_search:
            from . import ring

            symbols = ring.refine(
                x,
                col.float()[:, None],
                prior[sl, None].float(),
                scale,
                book,
                bits,
                symbols,
            )
        raw = _rows(symbols)
        v = _rotate(raw, bits).view(-1, m, k // 8, 8)
        out.column[sl].copy_(col)
        out.scale[sl].copy_(scale.reshape(-1, m, k // group))
        out.low[sl].copy_(((v & 3) << (2 * j)).sum(-1, dtype=torch.int32))
        if bits == 3:
            out.high[sl].copy_(
                ((v >> 2) << j).sum(-1, dtype=torch.int32).byte().view(torch.int16)
            )
    return out


@triton.jit
def _q(L, H, row, j, valid, B: tl.constexpr):
    off = row * 16 + j // 8
    word = tl.load(L + off, mask=valid, other=0).to(tl.int32)
    c = (word >> (2 * (j % 8))) & 3
    if B == 2:
        return c
    else:
        u = tl.load(H + off, mask=valid, other=0).to(tl.int32)
        return c | (((u >> (j % 8)) & 1) << 2)


@triton.jit
def _lookup(Ids, L, H, S, Book, Out, N: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0)
    i = tl.load(Ids + pos).to(tl.int64)
    valid = (i >= 0) & (i < N)
    j = tl.arange(0, 128)
    a = _q(L, H, i, j, valid, B)
    b = _q(L, H, i, tl.maximum(0, j - 1), valid, B)
    c = _q(L, H, i, tl.maximum(0, j - 2), valid, B)
    history = (tl.where(j > 0, b, 0) | (tl.where(j > 1, c, 0) << B)) & 15
    v = tl.load(Book + ((history << B) | a)).to(tl.float32)
    scale = tl.load(S + i, mask=valid, other=0.0).to(tl.float32)
    tl.store(Out + pos * 128 + j, tl.where(valid, v * scale, 0.0))


class Table(PackedEmbedding):
    """A PLE row has one RMS scale and one independent 128-symbol path."""

    trellis = True

    def __init__(self, rows, bits, device):
        if bits not in BOOKS:
            raise ValueError("Expected W2 or W3 PLE")
        super().__init__(rows, bits, device)
        self.centroids = _book(bits, device)

    def forward(self, ids):
        if not (
            ids.numel() < 2**24
            and ids.device == self.weight.device
            and ids.dtype == torch.int64
            and self.weight.is_cuda
            and not self.training
            and self.weight.device.index == torch.cuda.current_device()
            and self.centroids.dtype == self.scale.dtype == torch.float16
            and not ids.is_neg()
        ):
            raise ValueError("Expected int64 trellis indices on the packed GPU")
        y = self.weight.new_empty((*ids.shape, 128), dtype=torch.bfloat16)
        if ids.numel():
            _lookup[(ids.numel(),)](
                ids.contiguous(),
                self.weight,
                self.high,
                self.scale,
                self.centroids,
                y,
                self.num_embeddings,
                self.bits,
                num_warps=1,
            )
        return y

    def reference(self, ids):
        x = ids.reshape(-1)
        codes = _unpack(
            self.weight[x], self.high[x] if self.bits == 3 else self.high, self.bits
        )
        arr = _decode(codes, self.centroids, self.bits)
        return (arr * self.scale[x, None].float()).bfloat16().view(*ids.shape, 128)

    def fill(self, values, offset, *, signed_scales=False, rust_table=True):
        if not (
            type(signed_scales) is bool
            and type(rust_table) is bool
            and values.ndim == 2
            and values.shape[1] == 128
            and values.dtype == torch.bfloat16
            and values.size(0) % 2 == 0
            and 0 <= offset <= self.num_embeddings - len(values)
            and not values.is_neg()
            and values.is_contiguous()
        ):
            raise ValueError("Invalid PLE shard")
        for src in values.split(2**18):
            x = (
                src
                if src.device == self.weight.device
                else src.clone().to(self.weight.device)
            )
            if not bool(x.abs().amax() <= 64):
                raise ValueError("Expected finite PLE values")
            scale = x.float().square().mean(1).sqrt().half()
            from . import table_fit

            default = signed_scales and self.bits == 3
            if rust_table and (default or table_fit.active()):
                if not default:
                    table_fit.qualify(x.device, self.bits, signed_scales)
                low, high, scale = table_fit.solve(
                    x,
                    scale,
                    self.centroids,
                    bits=self.bits,
                    signed_scales=signed_scales,
                )
            else:
                low, high, scale = _choose(
                    x,
                    None,
                    None,
                    128,
                    scale,
                    self.centroids,
                    self.bits,
                    signed_scales=signed_scales,
                )
            sl = slice(offset, offset + len(x))
            self.weight[sl].copy_(low)
            if self.bits == 3:
                self.high[sl].copy_(high)
            self.scale[sl].copy_(scale)
            offset += len(x)


@cache
def qualify_table(device, bits):
    g = torch.Generator(device=device).manual_seed(614)
    x = torch.randn(128, 128, generator=g, device=device, dtype=torch.bfloat16)
    x[0].zero_()
    candidate = Table(len(x), bits, device)
    candidate.fill(x, 0, signed_scales=True)
    if bits == 3:
        # One small qualification at conversion time. The packed model
        # does not contain a reference solver or run it during inference.
        old = Table(len(x), bits, device)
        old.fill(x, 0, signed_scales=True, rust_table=False)
        for key in ("weight", "high", "scale"):
            if not torch.equal(
                getattr(candidate, key).view(torch.uint8),
                getattr(old, key).view(torch.uint8),
            ):
                raise RuntimeError("Signed W3 PLE conversion changed packed bytes")
    ids = torch.arange(len(x), device=device)
    if not torch.equal(
        candidate(ids).view(torch.int16), candidate.reference(ids).view(torch.int16)
    ):
        raise RuntimeError("Different trellis PLE bits")
    return True
