"""Independent plane indexing, tile addresses, invalid routes and projection bits."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import torch

import check_ptx


def levels(bits, dev):
    # Unique values for the 16 rows and every magnitude.
    return (
        (torch.arange(1, 16 * (1 << (bits - 1)) + 1, device=dev).float() / 1024)
        .bfloat16()
        .view(16, -1)
    )


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_cpu_prefix(bits, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import progressive as mod

    torch.manual_seed(172)
    n, m, k = 3, 2048, 512
    source = torch.randint(0, 256, (n, m, k // 32, 16), dtype=torch.uint8)
    payload = source[..., : 4 * bits].clone(memory_format=torch.contiguous_format)
    grid = levels(bits, "cpu")
    weights = mod.prepare(payload, grid, bits)
    gold = mod.reference(payload, grid, bits)
    assert weights.low.nbytes == payload.nbytes
    # Inspect lane words without using the shape transformation in prepare.
    for e, row, g in (
        (0, 0, 0),
        (1, 7, 1),
        (2, 2047, 15),
        (1, 17, 6),
        (0, 8, 7),
        (2, 33, 14),
    ):
        stream = int.from_bytes(bytes(payload[e, row, g].tolist()), "little")
        sign_magnitude = stream & ((1 << 64) - 1)
        sid = 0
        for j in range(4):
            parity = 0
            for i in range(8):
                pair = (sign_magnitude >> (2 * (2 * j + i % 2 + 8 * (i // 2)))) & 3
                parity ^= pair ^ (pair >> 1)
            sid |= (parity & 1) << j
        for i in range(32):
            pair = (stream >> (2 * i)) & 3
            q = (
                (pair & 1)
                | ((stream >> (64 + i) & 1) << 1)
                | ((stream >> (96 + i) & 1) << 2)
            )
            val = grid[sid, q] * (-1 if pair & 2 else 1)
            assert val == gold[e, row, 32 * g + i]
            idx = (
                ((e * m + row) // 16 * (k // 64) + g // 2) * 32
                + row % 8 * 4
                + (i % 8) // 2
            )
            word = 2 * (g % 2) + row % 16 // 8
            t = i // 8 * 2 + i % 2
            if bits == 4:
                a = int(weights.low[4 * idx + word])
                assert (a >> (4 * t)) & 7 == q
                assert (a >> (4 * ((t % 2) * 4 + t // 2) + 3)) & 1 == pair >> 1
            else:
                a = int(weights.low[2 * idx + word // 2])
                label = (0, 2, 1, 3, 4, 6, 5, 7)[t]
                assert (a >> (4 * label + 2 * (word % 2))) & 3 == pair
                if bits == 3:
                    b = int(weights.low[2 * n * m * k // 32 + idx])
                    assert (b >> (4 * label + word)) & 1 == q >> 1
    for value in (True, 1, 2.0, 5, None):
        with pytest.raises(ValueError):
            mod.prepare(payload, grid, value)
    with pytest.raises(ValueError):
        mod.prepare(payload, grid.fill_(float("nan")), bits)
    with pytest.raises(ValueError):
        replace(weights, table=weights.table[:-1]).validate()
    with pytest.raises(ValueError):
        replace(weights, low=weights.low[1:]).validate()
    if bits == 2:
        assert torch.isfinite(weights.table.view(torch.bfloat16)).all()


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("side", ["up", "down"])
def test_signature(bits, side):
    name = f"prefix{bits}_{side}"
    entries = [f".param .u64 .ptr .align 1 {name}_param_{j}" for j in range(5)]
    entries.append(f".param .u64 {name}_param_5")
    code = (
        ".version 9.0\n.target sm_121\n.address_size 64\n"
        + f".visible .entry {name}({', '.join(entries)}) {{ret;}}\n"
    )
    assert check_ptx.signatures(code) == {name: 6}
    with pytest.raises(ValueError):
        check_ptx.signatures(
            code.replace(entries[5], f".param .u64 .ptr .align 1 {name}_param_5")
        )


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("k", [2048, 512])
def test_cuda_prefix(gb10, bits, k):
    mod = import_module(gb10.__name__ + ".progressive")
    m = 1024 if k == 2048 else 2048
    n = 8
    raw = torch.randint(
        0, 256, (n, m, k // 32, bits * 4), device="cuda", dtype=torch.uint8
    )
    table = levels(bits, "cuda")
    op = mod.prepare(raw, table, bits)
    gold = mod.reference(raw, table, bits)
    for d in (1, 4, 8):
        ids = torch.rand(d, n, device="cuda").argsort(1)
        x = torch.randn(
            (d if k == 2048 else 8 * d, k), device="cuda", dtype=torch.bfloat16
        )
        vec = x.repeat_interleave(8, 0) if k == 2048 else x
        y = torch.cat(
            [
                torch.bmm(gold[r], z[:, :, None]).squeeze(-1)
                for r, z in zip(ids, vec.split(8), strict=True)
            ]
        )
        z = op.project(x, ids)
        assert torch.equal(z.view(torch.int16), y.view(torch.int16))
        ids[0, :4] = torch.tensor([-1, n, 2**32, -(2**63)], device="cuda")
        bad = op.project(x, ids)
        assert not bad[:4].view(torch.int16).any()
        assert torch.equal(bad[4:].view(torch.int16), y[4:].view(torch.int16))
        for args in ((x, ids.int()), (x.float(), ids), (x, ids[:, :7])):
            with pytest.raises(ValueError):
                op.project(*args)


def test_cuda_encoder(gb10):
    mod = import_module(gb10.__name__ + ".progressive")
    books = tuple(levels(k, "cuda") for k in (2, 3, 4))
    lut = mod.dictionary(books)
    # Include signed zero, small numbers, boundaries and both signs
    # of every allowed BF16 magnitude in the dictionary.
    allbits = torch.arange(0x4101, device="cuda").to(torch.int16).view(torch.bfloat16)
    values = torch.cat((allbits, -allbits))
    source = torch.nn.functional.pad(values, (0, 17 * 2048 - values.numel())).view(
        1, 17, 2048
    )
    a = mod.encode(source, lut)
    assert torch.equal(mod.encode(source, lut), a)
    assert a.nbytes == source.numel() // 2
    for val in (8.125, float("nan"), float("inf")):
        source[0, 0, 0] = val
        with pytest.raises(ValueError):
            mod.encode(source, lut)
    with pytest.raises(ValueError):
        mod.dictionary(books[::-1])
    with pytest.raises(ValueError):
        mod.encode(source, lut[:100])


@pytest.mark.parametrize("k", [2048, 512])
def test_last_refinement_bit(gb10, k):
    # The coarse plane has two u32s per 32 weights. A one-word stride
    # instead of two would silently read other valid, all-zero, coarse data.
    mod = import_module(gb10.__name__ + ".progressive")
    m = 1024 if k == 2048 else 2048
    payload = torch.zeros((9, m, k // 32, 12), dtype=torch.uint8, device="cuda")
    payload[-1, -1, -1, -1] = 128
    book = levels(3, "cuda")
    projection = mod.prepare(payload, book, 3)
    x = torch.zeros((1 if k == 2048 else 8, k), dtype=torch.bfloat16, device="cuda")
    x[:, -1] = 1
    labels = torch.arange(1, 9, device="cuda").view(1, 8)
    y = projection.project(x, labels)
    gold = book[0, 0].expand(8, m).clone()
    gold[-1, -1] = book[0, 2]
    assert torch.equal(y.view(torch.int16), gold.view(torch.int16))
