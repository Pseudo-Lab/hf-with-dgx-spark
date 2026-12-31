"""All BF16 codes, inline and direct exponents, and Qwen 4 routing orders."""

import importlib

import pytest
import torch


def load(api, device):
    exp = importlib.import_module(api.__name__ + ".exponent")
    binding = api.front.qualify(device)
    assert binding is not None
    return exp, binding


def components(raw, *, paired=False):
    # Independent PyTorch encoder. Inspect the Rust buffers, not just the
    # result of composing the Rust packer and unpacker.
    k = raw.size(-1)
    v = raw.view(torch.int16).view(-1, 2, 8, k // 128, 8, 2, 4, 2)
    v = v.permute(0, 3, 4, 1, 2, 6, 5, 7).reshape(-1, 16, 32, 4)
    lo = ((v & 127) | ((v >> 8) & 128)).byte().contiguous()
    e = ((v >> 7) & 255).transpose(1, 2).reshape(-1, 32, 64)
    rare = (e < 117) | (e > 123)
    ranks = rare.int().cumsum(-1, dtype=torch.int32) - 1
    digit = torch.where(e < 117, e - 105, e - 112).int() & 15
    payload = torch.where(rare, digit << ((ranks & 7) * 4), 0).sum(
        -1, dtype=torch.int32
    )
    literal = (
        ((e < 105) | (e > 127)).any(-1) | (rare.sum(-1) > 8) | ((payload >> 24) == -1)
    )
    direct = e[literal].byte().contiguous()
    payload[literal] = -(1 << 24) + torch.arange(
        len(direct), device=raw.device, dtype=torch.int32
    )
    q = torch.where(rare, 7, e - 117).view(-1, 32, 2, 8, 4).int()
    shift = torch.tensor([0, 8, 16, 24], device=raw.device, dtype=torch.int32)
    rows = (q << shift).sum(-1, dtype=torch.int32).permute(0, 2, 3, 1)
    a, b, c, d, f, g, u, t = rows.unbind(2)
    high = torch.stack(
        (
            a | (b << 3) | ((u & 0x03030303) << 6),
            c | (d << 3) | ((u & 0x04040404) << 4) | ((t & 0x01010101) << 7),
            f | (g << 3) | ((t & 0x06060606) << 5),
        ),
        2,
    )
    planes = torch.cat((high.view(-1, 6, 32), payload[:, None]), 1)
    if paired:
        return join_pairs(lo, planes, direct, rare.reshape(-1, 128).sum(-1))
    return lo, planes, direct


def reverse_bits(v):
    # Unroll the mathematical definition, independent of PTX brev.
    bits = torch.arange(32, dtype=torch.int64, device=v.device)
    return ((((v.long()[..., None] >> bits) & 1) << (31 - bits)).sum(-1)).int()


def join_pairs(low, high, direct, counts):
    left, right = high[:, 6].reshape(-1, 2).unbind(-1)
    hooks = high[:, 6].reshape(-1, 2)
    tags = left | reverse_bits(right)

    def marker(v):
        return v >> 24 == -1

    bad = (
        marker(left)
        | marker(right)
        | marker(tags)
        | marker(reverse_bits(tags))
        | (counts > 8)
    )
    extra = hooks[bad].clone()
    lines = (len(extra) + 7) // 8
    extra[marker(extra)] += lines
    words = high.new_zeros((lines, 16))
    words.view(-1)[: extra.numel()] = extra.flatten()
    tags[bad] = -(1 << 24) + torch.arange(
        len(extra), device=tags.device, dtype=torch.int32
    )
    paired = torch.cat((high[:, :6].reshape(-1, 384), tags.view(-1, 32)), dim=1)
    side = torch.cat((words, direct.view(torch.int32).reshape(-1, 16)))
    return low, paired, side, len(extra)


def test_decode_pair_markers():
    # CPU-only, 32 pairs. Both words may look empty when the digits
    # are all zero. Counts still force an overflow. Check the collisions
    # at the high byte and at the reversed high byte separately.
    high = torch.zeros((2, 7, 32), dtype=torch.int32)
    high[0, 6, :12] = torch.tensor(
        [0, 0, 0, 0xFF, 0xFF, 0, -(1 << 24), 0, 0x12, 0x34, 1, 0]
    )
    counts = torch.zeros(32, dtype=torch.int64)
    counts[:6] = torch.tensor([9, 2, 2, 1, 4, 1])
    direct = torch.arange(64, dtype=torch.uint8).view(1, 64)
    _, codes, side, count = join_pairs(None, high, direct, counts)
    assert count == 4
    assert codes[0, 384:388].tolist() == [-(1 << 24) + i for i in range(4)]
    assert codes[0, 388:390].tolist() == [0x2C000012, 1]
    assert side[0].tolist() == [0, 0, 0, 255, 255, 0, -(1 << 24) + 1, 0] + [0] * 8
    assert torch.equal(side[1].view(torch.uint8), direct[0])


@pytest.mark.parametrize("k", [2048, 512])
def test_paired_exponent_storage(gb10, same, k):
    m = 1024 if k == 2048 else 2048
    a = torch.full((1, m, k), 0.015625, device="cuda", dtype=torch.bfloat16)
    exp, binding = load(gb10, a.device)
    with pytest.raises(ValueError, match="boolean"):
        exp.Exponents(a, binding, paired=1)
    with pytest.raises(ValueError, match="boolean"):
        exp.Exponents(a, binding, vectorized=1)
    empty = exp.Exponents(a, binding, paired=True)
    assert not empty.vectorized
    assert empty.paired and empty.high.shape == (a.numel() // 4096, 416)
    assert empty.nbytes * 32 == 45 * a.numel() and empty.literals.numel() == 0
    with pytest.raises(ValueError, match="original"):
        empty._join()
    a.view(torch.int16).flatten()[-65536:] = torch.arange(65536, device="cuda").short()
    a[:, 0, :] = 2.0**-22  # digit zero, even with more than eight escapes
    b = torch.randn_like(a) * 0.03125
    c = torch.full_like(a, -0.0)
    for raw in (a, b, c):
        obj = exp.Exponents(raw, binding, paired=True)
        lo, hi, side, pairs = components(raw, paired=True)
        vector = exp.Exponents(raw, binding, vectorized=True)
        assert vector.paired and vector.vectorized
        assert vector.overflow_pairs == pairs
        assert vector.nbytes == obj.nbytes
        assert vector.low.shape == (raw.numel() // 512, 32, 4)
        with pytest.raises(ValueError, match="scalar"):
            vector._interleave()
        same(vector.low.transpose(1, 2).reshape_as(obj.low), obj.low)
        same(vector.high[:, 384:], obj.high[:, 384:])
        orig = obj.high[:, :384].view(-1, 4, 96)
        twin = vector.high[:, :384].view_as(orig)
        same(twin[:, :, :64:2], orig[:, :, :32])
        same(twin[:, :, 1:64:2], orig[:, :, 32:64])
        same(twin[:, :, 64:], orig[:, :, 64:])
        same(vector.literals, obj.literals)
        same(vector.restore(), raw)
        same(gb10.kernels.unpack(vector), raw)
        assert pairs == obj.overflow_pairs
        for v, t in zip((lo, hi, side), obj.buffers(), strict=True):
            same(t.view(v.dtype).reshape_as(v), v)
        same(obj.restore(), raw)
        same(gb10.kernels.unpack(obj), raw)
        if raw is c:
            assert pairs == raw.numel() // 128
            assert obj.literals.size(0) == raw.numel() // 64 + pairs // 8


@pytest.mark.parametrize("k", [2048, 512])
def test_bits(gb10, same, k):
    m = 1024 if k == 2048 else 2048
    data = torch.full((1, m, k), 0.015625, dtype=torch.bfloat16, device="cuda")
    exp, binding = load(gb10, data.device)
    obj = exp.Exponents(data, binding)
    assert obj.nbytes * 16 == 23 * data.numel()
    assert obj.literals.numel() == 0
    # Visit all BF16 words including subnormals, signed zeros, infinities and NaNs.
    data.view(torch.int16).flatten()[-65536:] = torch.arange(
        65536, device="cuda"
    ).short()
    # Four pairs of columns share lane indices across two output row groups.
    # Lanes 0 and 1 have eight escapes. The second hits the 0xff
    # payload marker. Lane 2 overflows. Lane 3 needs a raw exponent.
    for col in (0, 2, 4):
        for row in (0, 8):
            data[0, row, col : col + 2] = 1.0 if col == 2 else 2.0**-18
            data[0, row, col + 8 : col + 10] = 1.0 if col == 2 else 2.0**-18
    data[0, 0, 20] = 2.0**-18
    data[0, 0, 6] = -0.0
    for mat in (data, torch.randn_like(data) * 0.03125):
        obj = exp.Exponents(mat, binding)
        for expected, actual in zip(
            components(mat), (obj.low, obj.high, obj.literals), strict=True
        ):
            same(actual.view(expected.dtype).view_as(expected), expected)
        same(gb10.kernels.unpack(obj), mat)
        same(obj.reference(), mat)
        if mat is data:
            tag = obj.high.view(-1, 7, 32)[0, -1, :4]
            assert (tag >> 24).tolist() == [0x44, -1, -1, -1]
    with pytest.raises(ValueError):
        exp.Exponents(data[:, :, ::2], binding)
    with pytest.raises(ValueError):
        exp.Exponents(data.float(), binding)


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "paired,vectorized", [(False, False), (True, False), (True, True)]
)
def test_routed(gb10, same, k, paired, vectorized):
    m = 1024 if k == 2048 else 2048
    counts = (
        0,
        1,
        2,
        7,
        8,
        9,
        15,
        16,
        17,
        19,
        20,
        21,
        22,
        31,
        32,
        33,
        63,
        64,
        65,
        79,
        80,
        81,
        127,
        128,
        129,
        255,
    )
    n = len(counts)
    raw = torch.randn(n, m, k, device="cuda", dtype=torch.bfloat16) * 0.03125
    exp, binding = load(gb10, raw.device)
    raw[0, 0].zero_()
    raw[::3, 10, ::8] *= 2**24
    obj = exp.Exponents(raw, binding, paired=paired, vectorized=vectorized)
    for rows in (
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        12,
        15,
        16,
        17,
        24,
        31,
        48,
        63,
        64,
        65,
        97,
        127,
        128,
    ):
        # Simulate a real router with unique choices per position.
        ids = torch.rand((rows, n - 1), device=raw.device).topk(7).indices + 1
        ids = torch.nn.functional.pad(ids, (1, 0))
        x = torch.randn(
            rows if k == 2048 else rows * 8, k, device=raw.device, dtype=raw.dtype
        )
        values = x.repeat_interleave(8, 0) if k == 2048 else x
        ref = torch.cat(
            [
                torch.bmm(raw[l], v[:, :, None]).squeeze(-1)
                for l, v in zip(ids, values.split(8), strict=True)
            ]
        )
        same(obj.project(x, ids), ref)
        if 2 <= rows <= 8:
            same(obj.project(x, ids, mapped=gb10.kernels.fragments.coalesce(ids)), ref)
        if rows > 16:
            slots = gb10.front._gather(binding, ids, tile=32)
            if paired and not vectorized:
                with pytest.raises(ValueError, match="Invalid internal"):
                    obj.project(x, ids, mapped=slots)
            else:
                same(obj.project(x, ids, mapped=slots), ref)
    labels = torch.repeat_interleave(
        torch.arange(n, device=raw.device), torch.tensor(counts, device=raw.device)
    )
    _, plan = gb10.kernels.schedule(labels)
    x = torch.randn(len(labels), k, device=raw.device, dtype=raw.dtype)
    reference = torch.nn.functional.grouped_mm(x, raw.transpose(1, 2), offs=plan[0][:n])
    same(gb10.kernels.grouped(x, obj, plan), reference)
    with pytest.raises(ValueError):
        obj.project(x, ids)
    with pytest.raises(ValueError):
        obj.project(x[:1], ids.float())
    with pytest.raises(ValueError):
        obj.grouped(x[:-1], plan)
    with pytest.raises(ValueError, match="outside"):
        obj.project(x[: 1 if k == 2048 else 8], ids[:1].fill_(n))
    with pytest.raises(ValueError, match="outside"):
        _, invalid = gb10.kernels.schedule(labels.fill_(n))
        obj.grouped(x, invalid)


def test_qualify(gb10):
    device = torch.device("cuda", torch.cuda.current_device())
    exp, _ = load(gb10, device)
    assert exp.qualify(device) is not None
    assert exp.qualify(device, paired=True) is not None


def test_all_escape_prefixes(gb10, same):
    """Exercise every incoming rank, four-byte mask and escape nibble.

    Reach both ends of a half-tile including the 32-weight split.
    When rank + popcount(mask) > 8 the group must use the side table.
    """
    m, k = 2048, 512
    device = torch.device("cuda", torch.cuda.current_device())
    exp, binding = load(gb10, device)
    case = torch.arange(9 * 16 * 4 * 16, device=device, dtype=torch.int32)
    rank = case % 9
    mask = (case // 9) % 16
    offset = torch.tensor([8, 28, 32, 60], device=device)[(case // 144) % 4]
    roll = case // 576
    column = torch.arange(64, device=device, dtype=torch.int32)
    relative = column[None, :] - offset[:, None]
    marked = (column[None, :] < rank[:, None]) | (
        (relative >= 0)
        & (relative < 4)
        & ((mask[:, None] >> relative.clamp(0, 3)) & 1).bool()
    )
    index = marked.int().cumsum(1) - 1
    digit = (index + roll[:, None]) & 15
    rare = torch.where(digit < 12, digit + 105, digit + 112)
    exponents = torch.full((m * k // 64, 64), 120, device=device, dtype=torch.int32)
    exponents[: len(case)] = torch.where(marked, rare, 117 + column % 7)
    word = (exponents << 7) | column | ((column & 1) << 15)
    # Inverse of the lane permutation in components().
    raw = (
        word.short()
        .view(-1, 32, 16, 4)
        .transpose(1, 2)
        .reshape(-1, k // 128, 8, 2, 8, 4, 2, 2)
        .permute(0, 3, 4, 1, 2, 6, 5, 7)
        .reshape(1, m, k)
        .view(torch.bfloat16)
    )
    obj = exp.Exponents(raw, binding)
    assert obj.literals.size(0) == int((marked.sum(1) > 8).sum())
    same(obj.restore(), raw)
    # The unfolded MMA path consumes the same stream of escapes.
    ids = torch.zeros((1, 8), device=device, dtype=torch.long)
    x = torch.randn(8, k, device=device, dtype=raw.dtype)
    expected = torch.bmm(raw[ids[0]], x[:, :, None]).squeeze(-1)
    same(obj.project(x, ids), expected)
    shared = exp.Exponents(raw, binding, paired=True)
    same(shared.restore(), raw)
    same(shared.project(x, ids), expected)
    lo, hi, side, count = components(raw, paired=True)
    for v, t in zip((lo, hi, side), shared.buffers(), strict=True):
        same(t.view(v.dtype).reshape_as(v), v)
    assert count == shared.overflow_pairs

    # Force each paired prefill specialization through all of the escape
    # masks above, including the two half-tiles and overflowing records.
    for n in (2, 16, 17, 32, 33, 81, 129, 257):
        _, plan = gb10.kernels.schedule(torch.zeros(n, device=device, dtype=torch.long))
        features = torch.randn(n, k, device=device, dtype=raw.dtype)
        expected = torch.nn.functional.grouped_mm(
            features, raw.transpose(1, 2), offs=plan[0][:1]
        )
        same(shared.grouped(features, plan), expected)


def test_nibble_prefix():
    # The PTX PRMT selector 0x3120 uses byte order [0, 2, 1, 3].
    # Check every possible inline rank and four-byte escape mask.
    for rank in range(9):
        for mask in range(16):
            if rank + mask.bit_count() > 8:
                continue
            markers = [8 * ((mask >> j) & 1) for j in range(4)]
            word = sum(markers[j] << (8 * i) for i, j in enumerate((0, 2, 1, 3)))
            flags = ((word & 0x0808) << 1) | ((word & 0x08080000) >> 11)
            pointer = ((flags | rank) * 0x11111) & 0xFFFFFFFF
            for j in range(5):
                entering = rank + (mask & ((1 << j) - 1)).bit_count()
                assert (pointer >> (4 * j)) & 15 == entering


def test_vector_qualification(gb10):
    device = torch.device("cuda", torch.cuda.current_device())
    exp, binding = load(gb10, device)
    assert exp.qualify(device, vectorized=True) == binding
