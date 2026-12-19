"""Compare every encoded word under interleaved, reflected and tied inputs."""

import pytest
import torch


def solve(api, kind, bits, n, *, group=128, small=False):
    t = api.trellis
    table = kind == "ple"
    cyclic = kind == "cyc"
    m = 128 if table else 32
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn(
        (n, m), device=device, dtype=torch.bfloat16 if table else torch.float32
    )
    z = None if table else torch.randn_like(x).square()
    scale = x.reshape(-1, group).float().square().mean(1).sqrt().half()
    book = t._book(bits, device)
    if n >= 24:
        x[:4].zero_()
        x[4:8].fill_(-0.0)
        x[8:12].fill_(1)
        x[12:16].fill_(-2.5)
        x[16:20].mul_(1e-17)
        x[20:24].mul_(1e-32)
        scale[0] = 0
        scale[1] = 1
        scale[2] = -2
        scale[3] = -0.0
        if z is not None:
            z[4:8].zero_()
            z[8:12].fill_(0.5)
    if small:
        # All candidate pairs tie. The first transition and first final
        # state must win, including the provisional circular pass.
        book = book.clone().zero_()

    def search():
        return t.encode(x, scale, book, bits, z, group, cyclic=cyclic)

    return search


@pytest.mark.parametrize("kind", ["ple", "cyc", "exp"])
@pytest.mark.parametrize("bits", [2, 3])
def test_edges(gb10, same, kind, bits):
    table = kind == "ple"
    for n in (
        0,
        2 if table else 4,
        12,
        24,
        62 if table else 60,
        66 if table else 68,
        4092,
        4096,
    ):
        for ties in (False, True):
            call = solve(gb10, kind, bits, n, small=ties)
            expected = call()
            with gb10.rust_viterbi() as counts:
                actual = call()
            key = f"survivor_{kind}{bits}"
            assert dict(counts) == (
                {key: 1} if n and key in gb10.survivor.NAMES else {}
            )
            for x, y in zip(actual, expected, strict=True):
                same(x, y)
            if ties:
                assert not any(bool(x.count_nonzero()) for x in expected)


def test_slices_and_nondefault_stream(gb10, same):
    device = torch.device("cuda", torch.cuda.current_device())
    t = gb10.trellis
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        values = torch.randn((130, 128), device=device, dtype=torch.bfloat16)
        mask = torch.arange(0x4281, device=device, dtype=torch.int32)
        paired = torch.cat((mask, mask | 0x8000)).to(torch.int16)
        keep = torch.nn.functional.pad(paired, (0, (-len(paired)) % (128 * 2)))
        x = keep.view(torch.bfloat16).view(-1, 128)
        x = torch.cat((values[:14], x, values), dim=0)
        for bits in (2, 3):
            for signed in (True, False):
                a = t.Table(len(x) + 8, bits, device)
                b = t.Table(len(x) + 8, bits, device)
                a.fill(x, 4, signed_scales=signed)
                with gb10.rust_viterbi() as counts:
                    b.fill(x, 4, signed_scales=signed)
                key = f"survivor_ple{bits}"
                assert sum(counts.values()) == (
                    (4 if signed else 2) if key in gb10.survivor.NAMES else 0
                )
                for label in ("weight", "scale", "high"):
                    same(getattr(a, label)[4:-4], getattr(b, label)[4:-4])
    torch.cuda.current_stream().wait_stream(stream)


def test_opt_in(gb10, same):
    names = gb10.survivor.NAMES
    assert names and all(
        t in (32, 64, 128, 256) for t in gb10.survivor.THREADS.values()
    )
    with pytest.raises(TypeError), gb10.rust_viterbi(1):
        pass
    plain = solve(gb10, "cyc", 3, 64, group=64)
    cell = solve(gb10, "cyc", 3, 64)
    expected = plain()
    with gb10.rust_viterbi() as outer:
        with gb10.rust_viterbi(False) as inner:
            cell()
        assert not outer and not inner
        for a, b in zip(plain(), expected, strict=True):
            same(a, b)
        assert not outer
        cell()
        assert sum(outer.values()) == int("survivor_cyc3" in names)
    cell()
    assert sum(outer.values()) == int("survivor_cyc3" in names)


def test_validation(gb10):
    t = gb10.trellis
    n = 12
    x = torch.ones((n, 32), device="cuda")
    scale = torch.ones(n // 4, device=x.device, dtype=torch.float16)
    book = t._book(3, x.device)
    with gb10.rust_viterbi() as counts:
        for args in (
            (x[1:], scale, book, 3, x[1:]),
            (x, scale, book[:-1], 3, x),
            (x, scale[:-1], book, 3, x),
            (x, scale, book, 3, x.double()),
            (x, scale, book, 3, x[:, :31]),
        ):
            with pytest.raises(ValueError):
                t.encode(*args, cyclic=True)
        assert not counts
