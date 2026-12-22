"""Adaptive signed BF16 tables for the GB10 Qwen4 expert path.

One group spans the eight columns owned by one lane. With sign128=True,
walsh=True expands the 16 Walsh patterns over eight sets of levels.
The default for seven-bit tags covers all 128 even-parity sign patterns.
The table index costs four or seven bits per group. Use the padded representation
as an independent four-bit carrier for either precision. All preparation
takes place before graph capture. Projection only reads packed words.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from . import checks, front, microscale, parity, refine

# Enabled before graph capture. The table is never rewritten in global
# memory and can be shared with the other projections and graph replays.
_SINGLE_ROUTE = ContextVar("single_route_tables", default=())


_WARP_SIGNS = ContextVar("warp_signs", default=False)
_DIGITS = ContextVar("quint_digits", default="token")


@contextmanager
def quint_digits(mode="mul"):
    """Choose how to decode the same single-token quint84 packet stream."""
    if type(mode) is not str or mode not in (
        "token",
        "digits",
        "mul",
        "pair16",
        "pair8",
        "pair16d",
        "pair8d",
    ):
        raise ValueError("Expected a supported quint84 token mode")
    if mode != "token" and _WARP_SIGNS.get():
        raise ValueError("Separate digits use shared sign masks")
    handle = _DIGITS.set(mode)
    try:
        yield
    finally:
        _DIGITS.reset(handle)


@contextmanager
def warp_signs(enabled=True):
    """Select register masks only for a single-token dual Walsh launch."""
    if type(enabled) is not bool:
        raise ValueError("Expected a boolean mask choice")
    if enabled and _DIGITS.get() != "token":
        raise ValueError("Separate digits use shared sign masks")
    token = _WARP_SIGNS.set(enabled)
    try:
        yield
    finally:
        _WARP_SIGNS.reset(token)


_QUINT = ContextVar("quint_warps", default=((8, 8), (4, 8)))


@contextmanager
def quint_warps(*, token=(8, 8), panel=(4, 8)):
    """Choose up/down warp counts for the K-ordered decoder before capture."""
    for pair in (token, panel):
        if (
            type(pair) is not tuple
            or len(pair) != 2
            or any(type(n) is not int or n not in (4, 8) for n in pair)
        ):
            raise ValueError("Each 128-row scale supports four or eight warps")
    handle = _QUINT.set((token, panel))
    try:
        yield
    finally:
        _QUINT.reset(handle)


_VERIFIER = ContextVar("signed_verifier_widths", default=())


@contextmanager
def verifier_panels(widths=()):
    """Select verifier widths before capture. One-token kernels are unchanged."""
    if (
        type(widths) is not tuple
        or any(type(n) is not int or n not in (*range(2, 9), 16) for n in widths)
        or len(set(widths)) != len(widths)
    ):
        raise ValueError("Use distinct signed MTP widths 2..8 or 16")
    token = _VERIFIER.set(widths)
    try:
        yield
    finally:
        _VERIFIER.reset(token)


def _selected(up, down, n):
    # Keep the scalar fallback for legal eight-byte dictionary slices.
    if not up.sign128:
        return up.panel
    if up.panel or n in _VERIFIER.get():
        if (
            up.stream
            or down.stream
            or up.padded
            or down.padded
            or up.exceptions
            or down.exceptions
        ):
            raise ValueError("Use compact unmodified signed tables")
        return up.table.data_ptr() % 16 == down.table.data_ptr() % 16 == 0
    return False


@contextmanager
def single_route_tables(enabled=True, *, down_only=False):
    """Select compact sign decoders by input width before graph capture."""
    if type(enabled) is not bool or type(down_only) is not bool:
        raise ValueError("Use a boolean single-route policy")
    if down_only and not enabled:
        raise ValueError("Down-only routing requires single-route tables")
    # The up projection reads 2,048 columns. The down projection reads 512.
    widths = (512,) if down_only else (2048, 512)
    token = _SINGLE_ROUTE.set(widths if enabled else ())
    try:
        yield
    finally:
        _SINGLE_ROUTE.reset(token)


def _shape(raw):
    if not isinstance(raw, torch.Tensor) or raw.ndim != 3:
        raise ValueError("Expected one word per group of eight")
    n, m, groups = raw.shape
    s = (n, m, groups * 8)
    microscale.validate_shape(s)
    refine._tensor(raw, raw.shape, torch.int32, raw.device, 4)
    return s


def _levels(levels, sign128=False):
    rows = 128 if sign128 else 16
    if (
        type(sign128) is not bool
        or not isinstance(levels, torch.Tensor)
        or levels.shape not in ((rows, 4), (rows, 8))
    ):
        raise ValueError(f"Use {rows} rows of four or eight BF16 values")
    refine._tensor(levels, levels.shape, torch.bfloat16, levels.device, 2)
    if levels.device.type not in ("cpu", "cuda") or not bool((levels.abs() <= 8).all()):
        raise ValueError("Expected finite signed BF16 values in [-8,8]")
    return 2 if levels.size(1) == 4 else 3


def _ready(device):
    if not checks.supported(device) or torch.cuda.is_current_stream_capturing():
        raise ValueError("Prepare weights outside capture on the pinned GB10 backend")


def _op(device, name, *args, control=None):
    fn = parity._functions(device)[name]
    front._hit(name)
    front._launch(fn, *args, control=control)


@torch.no_grad()
def _check_walsh(levels, walsh, sign128=False):
    if type(walsh) is not bool:
        raise ValueError("Expected a boolean Walsh flag")
    if (walsh or sign128) and not torch.equal(
        levels[::2].view(torch.int16) ^ -32768, levels[1::2].view(torch.int16)
    ):
        raise ValueError("Signed patterns require exact sign mirrors")


def _sign_masks(device, *, sign128=False, walsh=False):
    if sign128 and not walsh:
        # The first seven signs determine the last by even parity.
        signs = []
        for t in range(128):
            prefix = [t & 1] + [(t & 1) ^ ((t >> j) & 1) for j in range(1, 7)]
            signs.append([128 * f for f in (*prefix, sum(prefix) % 2)])
        return torch.tensor(signs, device=device, dtype=torch.uint8).view(64, 16)

    # Each odd 16-byte row stores the signs for both tags of a mirror pair.
    # These are XOR masks for the high bytes of eight BF16 values, including zero.
    return torch.tensor(
        [
            [128 * ((t & 1) ^ (((t >> 1) & i).bit_count() & 1)) for i in range(8)]
            for t in range(128 if sign128 else 16)
        ],
        device=device,
        dtype=torch.uint8,
    ).view(-1, 16)


def reference(raw, levels, *, walsh=False, sign128=False):
    """Canonical words to BF16 without using the tiled layout or the GPU kernel."""
    n, m, k = _shape(raw)
    bits = _levels(levels, sign128)
    _check_walsh(levels, walsh, sign128)
    if raw.device != levels.device:
        raise ValueError("Place weights and tables together")
    code = torch.arange(8, device=raw.device, dtype=torch.int32)
    out = levels.new_empty(n, m, k)
    for src, dst in zip(raw.split(2), out.split(2), strict=True):
        row = src.view(-1, 4)
        table = (
            ((row >> 3) & 1) | ((row >> 6) & 2) | ((row >> 9) & 4) | ((row >> 12) & 8)
        )
        if sign128:
            table |= ((row >> 15) & 16) | ((row >> 18) & 32) | ((row >> 21) & 64)
        q = (row[..., None] >> (code * 4)) & ((1 << bits) - 1)
        idx = table[..., None]
        if walsh:
            h = (idx >> 1) & code
            idx = idx ^ ((h ^ (h >> 1) ^ (h >> 2)) & 1)
        elif sign128:
            # Reconstruct the seven-index-bit pattern independently of the CUDA table.
            signs = (idx >> code) & 1
            signs[..., 0] = 0
            signs[..., 7] = signs[..., 1:7].sum(-1) & 1
            idx = idx ^ signs
        val = levels[idx.long(), q.long()]
        dst.copy_(val.view(-1, 4, 4, 2).transpose(1, 2).reshape_as(dst))
    return out


def _active84(raw):
    """Reject inactive rows, 3-bit selectors or a set spare bit before packing."""
    # Extract the deposited tag without compacting its bits. This encoding
    # is strictly increasing, so unsigned comparisons stay exact.
    top = sum(((83 >> i) & 1) << (4 * i + 3) for i in range(7))
    invalid = ((raw & -0x3BBBBBBC) != 0) | ((raw & 0x08888888) > top)
    if invalid.any():
        raise ValueError("Expected two-bit selectors and signed tags in 0..83")


def _packet_words(planes):
    return 4 * ((planes + 4) // 5)


class Encoder:
    def __init__(self, levels, *, walsh=False, sign128=False):
        self.bits = _levels(levels, sign128)
        _check_walsh(levels, walsh, sign128)
        self.walsh = walsh
        self.sign128 = sign128
        rows = levels.size(0)
        dev = levels.device
        _ready(dev)
        self.levels = levels.clone()
        full = self.levels.repeat(1, 2) if self.bits == 2 else self.levels
        self.table = (
            full.view(torch.uint8)
            .view(rows, 8, 2)
            .transpose(1, 2)
            .contiguous()
            .view(torch.int32)
            .flatten()
        )
        if walsh or sign128:
            self.table.view(torch.uint8).view(rows, 16)[1::2].copy_(
                _sign_masks(dev, sign128=sign128, walsh=walsh)
            )
        self.lut = torch.empty((65536, rows), dtype=torch.int64, device=dev)
        _op(
            dev,
            "sign_dictionary" if sign128 else "lane_dictionary",
            512 * rows,
            128,
            full,
            self.lut,
        )

    def encode(self, x):
        """Return canonical words. Short panels of complete rows are accepted."""
        if not isinstance(x, torch.Tensor) or x.ndim != 3:
            raise ValueError("Pass expert, row, column")
        n, m, k = x.shape
        dev = x.device
        _ready(dev)
        if not (
            1 <= n <= 256 and k in (512, 2048) and 1 <= m <= 2097152 // k and m <= 2048
        ):
            raise ValueError("Invalid assignment size")
        refine._tensor(x, (n, m, k), torch.bfloat16, dev, 2)
        if type(self.sign128) is not bool or type(self.walsh) is not bool:
            raise ValueError("Invalid sign table")
        refine._tensor(
            self.lut, (65536, 128 if self.sign128 else 16), torch.int64, dev, 8
        )
        lo, hi = torch.aminmax(x)
        if not bool((lo >= -8) & (hi <= 8)):
            raise ValueError("Expected finite BF16 weights in [-8,8]")
        raw = x.new_empty((n, m, k // 8), dtype=torch.int32)
        _op(
            dev,
            ("sign_walsh_assign" if self.walsh else "sign_assign")
            if self.sign128
            else ("walsh_assign" if self.walsh else "lane_assign"),
            x.numel() // (32 if self.sign128 else 64),
            128,
            x,
            self.lut,
            raw,
        )
        return raw

    def pack(self, raw, *, padded=False, radix84=False):
        shape = _shape(raw)
        dev = raw.device
        _ready(dev)
        if (
            type(padded) is not bool
            or type(self.bits) is not int
            or self.bits not in (2, 3)
        ):
            raise ValueError("Invalid storage mode")
        if type(self.sign128) is not bool or type(self.walsh) is not bool:
            raise ValueError("Invalid sign table")
        refine._tensor(self.table, (512 if self.sign128 else 64,), torch.int32, dev, 8)
        mode = 4 if padded else self.bits
        planes = raw.numel() // 4
        if type(radix84) is not bool or (
            radix84 and (not self.sign128 or not self.walsh or padded or self.bits != 2)
        ):
            raise ValueError(
                "Five-digit packets require unpadded two-bit Walsh selectors"
            )
        if radix84:
            _active84(raw)
            tag_words = _packet_words(planes)
        else:
            tag_words = planes * 7 // 8 if self.sign128 else planes // 2
        words = raw.new_empty(planes * 4 if padded else planes * mode + tag_words)
        _op(
            dev,
            "radix84_pack" if radix84 else "sign_pack" if self.sign128 else "lane_pack",
            planes // 128,
            128,
            raw,
            words,
            control=mode * 2 + int(shape[2] == 2048),
        )
        return Projection(
            shape,
            self.bits,
            words,
            self.table,
            padded,
            walsh=self.walsh,
            sign128=self.sign128,
            radix84=radix84,
        )


@dataclass(frozen=True, eq=False)
class Projection:
    shape: tuple
    bits: int
    low: torch.Tensor
    table: torch.Tensor
    padded: bool
    pairs: bool = False
    walsh: bool = False
    sign128: bool = False
    exceptions: int = 0
    radix84: bool = False
    striped: bool = False
    dual: bool = False
    quint: bool = False

    def _width(self):
        if self.radix84:
            raise ValueError("Packet padding depends on the number of groups")
        if self.sign128:
            return 32 if self.padded else 8 * self.bits + 7
        return 40 if self.padded else 10 * self.bits + 5

    def _format(self):
        if self.radix84:
            if self.dual:
                return "quint84" if self.quint else "dual84"
            return "stripe84" if self.striped else "radix84"
        tail = f"_fix{self.exceptions}" if self.exceptions else ""
        return f"{self._family()}{self._width()}{tail}"

    def _family(self):
        if self.sign128:
            return "sign128_"
        return "walsh" if self.walsh else "pair" if self.pairs else "lane"

    def validate(self):
        microscale.validate_shape(self.shape)
        if (
            type(self.bits) is not int
            or self.bits not in (2, 3)
            or type(self.padded) is not bool
            or type(self.pairs) is not bool
            or type(self.walsh) is not bool
            or type(self.sign128) is not bool
            or (self.pairs and (self.walsh or self.sign128))
            or type(self.quint) is not bool
            or (self.quint and not self.dual)
            or type(self.dual) is not bool
            or (self.dual and not self.striped)
            or type(self.striped) is not bool
            or (self.striped and not self.radix84)
            or type(self.radix84) is not bool
            or (
                self.radix84
                and (
                    self.padded
                    or not self.sign128
                    or not self.walsh
                    or self.bits != 2
                    or self.exceptions != 0
                )
            )
            or type(self.exceptions) is not int
            or self.exceptions not in (0, 320, 2048)
            or (self.exceptions and (not self.sign128 or self.padded or self.bits != 3))
            or not isinstance(self.low, torch.Tensor)
        ):
            raise ValueError("Invalid adaptive expert metadata")
        n, m, k = self.shape
        size = (
            n * m * k // 8 if self.padded else (n * m * k // 64) * (2 * self.bits + 1)
        )
        if self.radix84:
            planes = n * m * k // 32
            size = planes * 2 + _packet_words(planes)
        elif self.sign128 and not self.padded:
            size = n * m * k // 256 * self._width() + n * self.exceptions * 4
        shape = (size // 4, 4) if self.quint else (size,)
        refine._tensor(self.low, shape, torch.int32, self.low.device, 16)
        words = 512 if self.sign128 else 64
        if self.pairs:
            words = 256 if self.bits == 2 and not self.padded else 1024
        if self.dual:
            words = 42 * 4
        if self.striped:
            words += n * m // (128 * 4)
        refine._tensor(
            self.table,
            (words,),
            torch.int32,
            self.low.device,
            16 if self.striped else 8,
        )
        return n, m, k

    def project(self, x, labels, *, stream=False):
        """Project separate routes. Streaming only changes reads of compact words."""
        n, m, k = self.validate()
        dev = self.low.device
        if (
            not checks.supported(dev)
            or not isinstance(labels, torch.Tensor)
            or labels.ndim != 2
            or not 1 <= len(labels) <= 128
        ):
            raise ValueError("Use 1..128 independent GB10 rows")
        size = len(labels)
        refine._tensor(labels, (size, 8), torch.int64, dev, 8)
        refine._tensor(x, (size if k == 2048 else size * 8, k), torch.bfloat16, dev, 4)
        if type(stream) is not bool or (
            stream and (self.padded or self.pairs or self.exceptions or self.radix84)
        ):
            raise ValueError("Streaming requires compact scalar tables")
        family = "_stream" if stream else ""
        # A sliced int32 table aligned to eight bytes is still valid.
        # Only the token entries may issue a 16-byte global table load.
        single = (
            self.sign128
            and not self.padded
            and size == 1
            and not stream
            and k in _SINGLE_ROUTE.get()
            and self.table.data_ptr() % 16 == 0
        )
        if single:
            family = "_warp" if self.dual and _WARP_SIGNS.get() else "_token"
            if self.quint and family == "_token":
                family = "_" + _DIGITS.get()
        op = f"{self._format()}{family}_" + ("up" if k == 2048 else "down")
        out = x.new_empty((8 * size, m))
        warps = 4 if k == 2048 else 8
        if stream:
            warps = 16 if self.bits == 2 else (2 if k == 2048 else 4)
        if single and self.quint:
            warps = _QUINT.get()[0][int(k == 512)]
        elif single and (self.exceptions or self.striped):
            warps = 8
        elif single:
            warps = (
                (8 if k == 2048 else 16) if self.bits == 2 else (4 if k == 2048 else 8)
            )
        front._hit(op)
        front._launch(
            parity._functions(dev)[op],
            m // (16 * warps),
            32 * warps,
            x,
            self.low,
            self.table,
            labels,
            out,
            rows=size * 8,
            control=2 * n,
        )
        return out


def scale_stripes(op, codes):
    """Attach a BF16 multiplier for each 128-row stripe of a packed projection.

    The caller must assign the words with the scaled reconstruction levels.
    The unscaled Encoder.encode does not fit these codes. A byte c represents
    the BF16 word 0x3f00+c, with no clamping or special cases.
    """
    from dataclasses import replace

    if type(op) is not Projection or not op.radix84 or op.striped:
        raise ValueError("Use an unscaled radix84 projection")
    n, m, _ = op.validate()
    dev = op.table.device
    _ready(dev)
    refine._tensor(codes, (n, m // 128), torch.uint8, dev, 1)
    rows = op.table.view(torch.uint8).view(64, 32)
    # The two-bit table duplicates the four low and high bytes. Keep
    # all four BF16 pairs together, then attach the corresponding sign
    # masks. An aligned 16-byte read now suffices per table entry.
    pairs = torch.stack((rows[:, :4], rows[:, 8:12]), dim=-1).reshape(64, 8)
    masks = rows[:, 16:].reshape(128, 8)
    data = torch.cat((pairs.repeat_interleave(2, dim=0), masks), dim=1)
    book = torch.cat((data.flatten(), codes.flatten())).view(torch.int32)
    result = replace(op, table=book, striped=True)
    result.validate()
    return result


@torch.no_grad()
def dual_stripes(op, codes, levels):
    """Use two four-level banks per Walsh pair, split after symbol four.

    Supply words assigned with this exact split, signed table and row
    multipliers. Only the bounded packet stream is reused. All 42 rows
    are in tag-pair order and each contains eight unscaled BF16 values.
    """
    from dataclasses import replace

    if type(op) is not Projection or not op.radix84 or op.striped:
        raise ValueError("Use an unscaled radix84 projection")
    n, m, _ = op.validate()
    dev = op.table.device
    book = _dual_table(levels, codes, n, m, dev)
    result = replace(op, table=book, striped=True, dual=True)
    result.validate()
    return result


def _dual_table(levels, codes, n, m, dev):
    _ready(dev)
    refine._tensor(codes, (n, m // 128), torch.uint8, dev, 1)
    refine._tensor(levels, (42, 8), torch.bfloat16, dev, 2)
    banks = levels.view(42, 2, 4)
    if not bool((levels.abs() <= 8).all()) or not bool(
        (banks[:, :, :-1] <= banks[:, :, 1:]).all()
    ):
        raise ValueError("Use two sorted four-level banks in [-8,8] per pair")
    book = torch.cat((levels.view(torch.uint8).flatten(), codes.flatten())).view(
        torch.int32
    )
    return book


@torch.no_grad()
def quintets(raw, codes, levels):
    """Pack five consecutive K64 panels into one packet per lane.

    The remaining two or three panels per row tile share a single
    stream. The same 4+4 Walsh levels and scaled selectors apply.
    Keep storage rank two to reject confused metadata before dispatch.
    """
    shape = _shape(raw)
    n, m, k = shape
    book = _dual_table(levels, codes, n, m, raw.device)
    _active84(raw)
    planes = raw.numel() // 4
    words = raw.new_empty(((planes * 2 + _packet_words(planes)) // 4, 4))
    _op(
        raw.device,
        "quint84_pack",
        planes // 128,
        128,
        raw,
        words,
        control=4 + int(k == 2048),
    )
    result = Projection(
        shape,
        2,
        words,
        book,
        False,
        walsh=True,
        sign128=True,
        radix84=True,
        striped=True,
        dual=True,
        quint=True,
    )
    result.validate()
    return result


def _groups(labels):
    """Build one private schedule and share it across both expert projections."""
    if (
        not isinstance(labels, torch.Tensor)
        or labels.ndim != 2
        or not 1 <= len(labels) <= 2048
        or not checks.supported(labels.device)
    ):
        raise ValueError("Use 1..2048 sets of eight contiguous GB10 labels")
    dev = labels.device
    refine._tensor(labels, (len(labels), 8), torch.int64, dev, 8)
    keys, order = labels.flatten().sort()
    slots = labels.numel()
    jobs = labels.new_empty((min(slots, len(labels) + 224), 9), dtype=torch.int32)
    _op(dev, "lane_jobs", 1, 256, keys, order, jobs, control=slots)
    return jobs


def grouped(x, labels, up, down, act):
    """Grouped equivalent of the two independent project() calls for one prompt.

    Return the original route order for the existing gated sum. No descriptor
    can be supplied by a caller. Invalid expert IDs still produce zero rows.
    """
    if type(up) is not Projection or type(down) is not Projection:
        raise ValueError("Use prepared adaptive-table projections")
    e, m, k = up.validate()
    if (
        (m, k) != (1024, 2048)
        or down.validate() != (e, 2048, 512)
        or up.pairs is not down.pairs
        or up.walsh is not down.walsh
        or up.sign128 is not down.sign128
        or up.exceptions != down.exceptions
        or up.radix84 is not down.radix84
        or up.striped is not down.striped
        or up.dual is not down.dual
        or up.quint is not down.quint
        or up.low.device != down.low.device
        or not isinstance(labels, torch.Tensor)
        or labels.device != up.low.device
    ):
        raise ValueError("Use paired Qwen4 experts on the labels' device")
    dev = up.low.device
    jobs = _groups(labels)
    n = len(labels)
    slots = 8 * n
    functions = parity._functions(dev)

    def project(op, inputs):
        _, m, k = op.shape
        refine._tensor(inputs, (n if k == 2048 else slots, k), torch.bfloat16, dev, 4)
        name = f"{op._format()}_batch_" + ("up" if k == 2048 else "down")
        warps = 4 if k == 2048 else 8
        result = inputs.new_zeros((slots, m))
        front._hit(name)
        front._launch(
            functions[name],
            m // (16 * warps),
            32 * warps,
            inputs,
            op.low,
            op.table,
            jobs,
            result,
            rows=len(jobs),
            control=(slots << 9) | e,
        )
        return result

    gate, value = project(up, x).chunk(2, -1)
    return project(down, act(gate) * value)


def _panel(binding, x, ids, up, down):
    """Prepare up/down launches once for labels produced by route.select.

    This is a private part of moe.block. Unlike grouped(), these labels
    never come from a caller. Every row has eight valid int64 choices, so
    gather can reuse the same 9-word descriptor for up and down and every
    output slot is written exactly once. There is no host read in a replay.
    """
    if (
        type(up) is not Projection
        or type(down) is not Projection
        or up.padded
        or down.padded
        or up.pairs
        or down.pairs
        or up.walsh is not down.walsh
        or up.sign128 is not down.sign128
        or up.exceptions
        or down.exceptions
        or up.radix84 is not down.radix84
        or up.striped is not down.striped
        or up.dual is not down.dual
        or up.quint is not down.quint
        or up.bits != down.bits
        or not isinstance(ids, torch.Tensor)
        or ids.ndim != 2
        or not 2 <= len(ids) <= 16
        or binding is None
    ):
        raise ValueError("Use compact scalar tables with 2..16 verifier positions")
    e, m, k = up.validate()
    dev = up.low.device
    if (
        (m, k) != (1024, 2048)
        or down.validate() != (e, 2048, 512)
        or down.low.device != dev
        or not checks.supported(dev)
    ):
        raise ValueError("Expected a matched GB10 projection pair")
    n = len(ids)
    slots = 8 * n
    refine._tensor(ids, (n, 8), torch.int64, dev, 8)
    refine._tensor(x, (n, 2048), torch.bfloat16, dev, 16)
    _, functions, launch = binding
    if up.sign128 and (up.table.data_ptr() % 16 or down.table.data_ptr() % 16):
        raise ValueError("Signed panel tables require 16-byte alignment")
    jobs, packed = front._gather(binding, ids, activation=x)
    base = f"{up._format()}_vector"
    sizes = (2 if up.bits == 2 else 4, 2)
    if up.sign128:
        sizes = {
            "sign128_23": (4, 4),
            "sign128_31": (4, 8),
            "radix84": (4, 8),
            "stripe84": (4, 8),
            "dual84": (4, 8),
            "quint84": _QUINT.get()[1],
        }[up._format()]
    config = ((base + "_up", sizes[0]), (base + "_down", sizes[1]))

    def project(inputs, first):
        op = up if first else down
        _, width, inner = op.shape
        refine._tensor(inputs, (n if first else slots, inner), torch.bfloat16, dev, 16)
        name, warps = config[0 if first else 1]
        result = inputs.new_empty((slots, width))
        front._hit(name)
        launch(
            functions[name],
            width // (16 * warps),
            32 * warps,
            inputs,
            op.low,
            op.table,
            jobs,
            result,
            rows=slots,
            control=(slots << 9) | e,
        )
        return result

    return project, packed
