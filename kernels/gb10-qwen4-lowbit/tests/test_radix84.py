"""Bounded five-digit packets, exact integer unpack and direct BF16 products."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import lane_tables

    return lane_tables


def deposit(t):
    return sum(((t >> i) & 1) << (4 * i + 3) for i in range(7))


def test_reciprocals():
    assert 84**5 <= 2**32 < 85**5
    # All 2^32 possible packets, including unused encodings, are covered
    # by this integer error bound. Also probe both sides of quotient edges.
    for s, magic in enumerate((0, 0xC30C30C4, 0x949B92DE, 0xE27328F1, 0xAC8880B8)):
        d = 21**s
        e = 4 * s + (s + 1) // 4
        if s:
            assert 1 << e <= d < 2 << e
            assert magic == ((1 << (32 + e)) + d - 1) // d
            max_y = (2**32 - 1) >> (s * 2)
            assert 0 <= max_y * (magic * d - (1 << (32 + e))) < (1 << (32 + e))
        for b in (0, 1, 83, 84, 85, 84 ** (4 - s), (2**32 - 1) // 84**s):
            for i in (-1, 0, 1):
                x = max(0, min(2**32 - 1, b * 84**s + i))
                got = ((x >> (2 * s)) * magic >> (32 + e)) if s else x
                assert got == x // 84**s


def test_guard(api):
    tags = deposit(torch.arange(128, dtype=torch.int32))
    api._active84(tags[:84] | 0x33333333)
    for w in [*tags[84:].tolist(), *(4 << (i * 4) for i in range(8)), -(2**31)]:
        with pytest.raises(ValueError):
            api._active84(torch.tensor([0, w], dtype=torch.int32))
    assert sum(
        api._packet_words(n) * 4 - n * 16 / 5 for n in (1 << 24, 1 << 23)
    ) * 40 == pytest.approx(768)


def samples(n, m, k):
    shape = (n, m, k // 8)
    rnd = torch.Generator().manual_seed(5741 + k + n)
    rows = torch.randint(84, shape, dtype=torch.int32, generator=rnd)
    rows[0, :16].fill_(83)
    rows[-1, -16:].zero_()
    selectors = (
        torch.randint(2**31 - 1, shape, generator=rnd, dtype=torch.int32) & 0x33333333
    )
    return selectors | deposit(rows), rows


def reference(raw, tags):
    # [expert, row block, row half, local row, K64, K32, column]
    # maps to one set of four records per thread.
    def order(x):
        return (
            x.view(x.size(0), x.size(1) // 16, 2, 8, x.size(2) // 8, 2, 4)
            .permute(0, 1, 4, 3, 6, 5, 2)
            .reshape(-1, 4)
            .long()
        )

    data = order(raw) & 0x33333333
    pairs = (data[:, ::2] + 4 * data[:, 1::2]).flatten()
    words = order(tags)
    packet = torch.nn.functional.pad(words, (0, 0, 0, (-len(words)) % 5)).view(-1, 5, 4)
    bases = 84 ** torch.arange(5, dtype=torch.long)
    high = (packet * bases[:, None]).sum(1).flatten()
    assert high.max() == 84**5 - 1
    return torch.cat((pairs, high)).int()


def levels():
    z = torch.arange(128 * 4, dtype=torch.float32).view(128, 4)
    z = ((z - 142) / 2048).bfloat16()
    z[0, 1] = 0.0
    z[1::2].copy_(-z[::2])
    z[84:] = z[:44]
    return z


@pytest.mark.parametrize("experts", [1, 2, 3, 4, 5])
def test_tail(api, experts):
    # K=2048 contributes 65536 lanes per expert, K=512 contributes
    # 32768. Both shapes therefore see every remainder modulo five.
    for m, k in ((1024, 2048), (2048, 512)):
        n = experts * m * k // 32
        assert n % 128 == 0 and api._packet_words(n) <= n
        assert api._packet_words(n) % 4 == 0
        assert 0 <= api._packet_words(n) // 4 * 5 - n < 5
        assert api._packet_words(n) // 4 - 1 == (n - 1) // 5


@pytest.mark.parametrize("experts", [1, 2, 3, 4, 5])
def test_packet(gb10, experts, same):
    mod = import_module(gb10.__name__ + ".lane_tables")
    nested = import_module(gb10.__name__ + ".nested")
    enc = mod.Encoder(levels().cuda(), walsh=True, sign128=True)
    ops = []
    plain = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw, indices = samples(experts, m, k)
        w = raw.cuda()
        standard = enc.pack(w)
        folded = enc.pack(w, radix84=True)
        assert folded.validate() == (experts, m, k)
        same(folded.low.cpu(), reference(raw, indices))
        for broken in (
            replace(folded, low=folded.low[:-1]),
            replace(folded, exceptions=320),
            replace(folded, radix84=1),
            replace(folded, radix84=False),
            replace(folded, padded=True),
            replace(folded, walsh=False),
            replace(folded, bits=3),
        ):
            with pytest.raises(ValueError):
                broken.validate()
        with pytest.raises(ValueError):
            enc.pack(w, padded=True, radix84=True)
        bad = w.clone()
        bad[-1, -1, -1] = deposit(84)
        with pytest.raises(ValueError):
            enc.pack(bad, radix84=True)
        with pytest.raises(ValueError):
            nested.Expert(folded, panel=True)
        with pytest.raises(ValueError):
            nested.Expert(folded, stream=True)
        gold = mod.reference(w, enc.levels, walsh=True, sign128=True)
        restored = nested.Expert(folded, grouped=True).view()
        assert restored.radix84
        for count in (1, 3):
            ids = (torch.arange(8 * count, device="cuda") % experts).view(count, 8)
            x = torch.randn(
                count if k == 2048 else count * 8,
                k,
                device="cuda",
                dtype=torch.bfloat16,
            )
            x[0, ::17] = -0.0
            v = x.repeat_interleave(8, 0) if k == 2048 else x
            target = torch.cat(
                [
                    torch.bmm(gold[i], r.unsqueeze(-1)).squeeze(-1)
                    for i, r in zip(ids, v.split(8), strict=True)
                ]
            )
            same(standard.project(x, ids), target)
            same(restored.project(x, ids), target)
            with mod.single_route_tables(), mod.front.observe() as calls:
                same(restored.project(x, ids), target)
            assert calls == [
                "radix84"
                + ("_token" if count == 1 else "")
                + ("_up" if k == 2048 else "_down")
            ]
            if count == 1:
                bad_ids = torch.tensor(
                    [[-1, experts, 256, 2**32, 2**61, -(2**63), 2**48, 9999]],
                    device="cuda",
                )
                with mod.single_route_tables():
                    assert not restored.project(x, bad_ids).view(torch.int16).any()
                with pytest.raises(ValueError):
                    restored.project(x, ids, stream=True)
        plain.append(standard)
        ops.append(restored)

    ids = torch.randint(experts, (67, 8), device="cuda")
    ids[0, :3] = torch.tensor([2**32, -1, 256], device="cuda")
    x = torch.randn(67, 2048, dtype=torch.bfloat16, device="cuda")
    act = torch.nn.functional.silu
    want = mod.grouped(x, ids, *plain, act)
    with mod.front.observe() as calls:
        same(mod.grouped(x, ids, *ops, act), want)
    assert calls == ["lane_jobs", "radix84_batch_up", "radix84_batch_down"]
    with pytest.raises(ValueError):
        mod.grouped(x, ids, ops[0], plain[1], act)


def test_whole_projection(api):
    import lane_model_run as build

    raw, tags = samples(4, 2048, 512)
    x = reference(raw, tags)
    panel = levels()
    grid = panel.repeat(1, 2).view(torch.uint8).view(128, 8, 2)
    table = grid.transpose(1, 2).contiguous().view(torch.int32).flatten()
    table.view(torch.uint8).view(128, 16)[1::2].copy_(
        api._sign_masks("cpu", sign128=True, walsh=True)
    )
    op = api.Projection(
        (4, 2048, 512), 2, x, table, False, walsh=True, sign128=True, radix84=True
    )
    build.complete(panel, raw, op, walsh=True, sign128=True)
    for index, value in ((0, 1), (-1, 84**2), (x.numel() // 2, 1)):
        bad = x.clone()
        bad[index] ^= value
        with pytest.raises(ValueError):
            build.complete(panel, raw, replace(op, low=bad), walsh=True, sign128=True)
