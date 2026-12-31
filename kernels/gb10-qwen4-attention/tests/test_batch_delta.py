"""Every intermediate attention result and every materialized FP32 slot."""

import pytest
import torch


def test_private_write_period(kernel):
    delta = kernel.batch_delta
    assert delta.plan(None) is None
    with kernel.rust_batch_state(period=3, warps=4) as outer:
        with kernel.rust_batch_state(period=1, warps=16) as inner:
            assert not inner and delta._config.get() == (1, 16, inner)
        assert delta._config.get() == (3, 4, outer)
    assert delta.plan(None) is None
    for p, w in ((True, 8), (2, 4.0), (5, 4), (0, 4), (1, 2), (1, 32)):
        with pytest.raises(ValueError), kernel.rust_batch_state(period=p, warps=w):
            pytest.fail("Invalid policy")


@pytest.mark.parametrize("warps", [4, 8, 16])
@pytest.mark.parametrize("n", [2, 5, 8])
@torch.inference_mode()
def test_graph_update(gb10, kernel, same, warps, n):
    dev = torch.device("cuda", torch.cuda.current_device())

    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=dev)

    mod = kernel.batch_delta
    coeff = kernel.decay._make(bf(32), bf(32))
    tables = kernel.tables.lookup(dev)
    s = torch.randn(n, 32, 128, 128, device=dev)
    hist = bf(n, 8192, 4)
    w = bf(8192, 1, 4)
    x = bf(n, 1, 8192)
    ab = bf(n, 2, 32)
    stream = torch.cuda.Stream()
    direct = kernel.window.independent
    with kernel.rust_batch_state(period=4, warps=warps) as counts:
        plan = mod.plan(dev)
        stripe = plan.bind(s)
        assert plan.nbytes == 4 + 3 * n * 32 * 260 * 4
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            direct(x, ab, w, hist, s, coeff, tables, pending=stripe)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            result = direct(x, ab, w, hist, s, coeff, tables, pending=stripe)
    assert counts == {f"batch_delta{warps}": 1}
    # Include full cycles, short tails, exact zeros, and subnormals.
    for period in (1, 2, 3, 4):
        plan.period = period
        s.normal_()
        s[0].mul_(2.0**-119)
        s[-1].fill_(-0.0)
        hist.normal_()
        hist[0].mul_(2.0**-120)
        hist[-1].fill_(-0.0)
        full, previous = s.clone(), hist.clone()
        for run in (1, 2, 3, 4, 5):
            for j in range(run):
                x.normal_()
                x[0].mul_(2.0**-119)
                x[-1].fill_(-0.0)
                ab.normal_()
                ab[0, 0, :4] = torch.tensor([-100.0, 0.0, 1.0, 30.0], device=dev)
                baseline = s.clone()
                wanted = direct(x, ab, w, previous, full, coeff, tables)
                result.view(torch.int16).fill_(-1)
                plan.replay(g)
                same(result, wanted)
                same(hist, previous)
                if (j + 1) % period:
                    same(s, baseline)
                else:
                    same(s, full)
            plan.finish()
            plan.finish()
            same(s, full)
            assert plan.depth == 0 and plan.command.item() == 4
            # A fresh slot must not inherit any work from the preceding one.
            s[0].normal_()
            full[0].copy_(s[0])
            stripe.records.fill_(float("nan"))
    with pytest.raises(ValueError):
        stripe.launch(x, ab, s.clone(), result, coeff, tables[1])
    with pytest.raises(ValueError):
        stripe.launch(x, ab, s, result, (coeff[0], coeff[1].clone()), tables[1])
    with pytest.raises(ValueError):
        plan.bind(s[:1])
    with pytest.raises(ValueError):
        plan.bind(s.transpose(-1, -2))


@pytest.mark.parametrize(
    "period,n,vector,pack_exponents,warps",
    [
        (5, 2, False, False, 16),
        (8, 8, False, False, 16),
        (9, 2, False, False, 16),
        (16, 8, False, False, 16),
        (8, 2, True, False, 16),
        (8, 5, True, False, 16),
        (8, 8, True, False, 16),
        pytest.param(8, 2, True, True, 16, id="exponents2"),
        pytest.param(8, 5, True, True, 16, id="exponents5"),
        pytest.param(8, 8, True, True, 16, id="exponents8"),
        pytest.param(8, 2, True, True, 4, id="striped2"),
        pytest.param(8, 5, True, True, 4, id="striped5"),
        pytest.param(8, 8, True, True, 4, id="striped8"),
    ],
)
@torch.inference_mode()
def test_extended_replay(gb10, kernel, same, period, n, vector, pack_exponents, warps):
    dev = torch.device("cuda", torch.cuda.current_device())

    def bf(*shape):
        return torch.randn(shape, device=dev, dtype=torch.bfloat16)

    x = bf(n, 1, 8192)
    ab = bf(n, 2, 32)
    y = bf(n, 32, 128)
    expected = torch.empty_like(y)
    s = torch.randn(n, 32, 128, 128, device=dev)
    coeff = kernel.decay._make(bf(32), bf(32))
    sigmoid = kernel.tables.lookup(dev)[1]
    stream = torch.cuda.Stream()
    limit = 8 if period <= 8 else 16
    with kernel.rust_batch_state(
        period=period, warps=warps, vector=vector, pack_exponents=pack_exponents
    ) as ledger:
        plan = kernel.batch_delta.plan(dev)
        stripe = plan.bind(s)
        assert plan.limit == limit and plan.nbytes == 4 + (limit - 1) * n * 32 * 260 * 4
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            stripe.launch(x, ab, s, y, coeff, sigmoid)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                stripe.launch(x, ab, s, y, coeff, sigmoid)
        torch.cuda.current_stream().wait_stream(stream)
        name = "batch_delta16_v8" if vector else f"batch_delta16_l{limit}"
        if pack_exponents:
            name = f"batch_delta{warps}_e8"
        assert ledger == {name: 1}
        if vector:
            bad = s.new_empty(s.numel() + 1)[1:].view_as(s)
            with pytest.raises(ValueError):
                plan.bind(bad)
    lengths = [*range(1, period)] if vector else []
    lengths += list(range(period, period + period))
    if vector:
        lengths.extend([16, 17, 24])
    for length in lengths:
        tail = length % period
        s.normal_()
        s[0, 0].mul_(2.0**-119)
        s[-1, -1].fill_(-0.0)
        ref = s.clone()
        stripe.records.fill_(float("nan"))
        for i in range(length):
            x.normal_()
            x[-1].fill_(-0.0)
            ab.normal_()
            ab[0, 0, :4] = torch.tensor([-100.0, 0.0, 1.0, 30.0], device=dev)
            old = s.clone()
            kernel.window._batch_advance[(256, n)](
                x,
                ab,
                ref,
                expected,
                *coeff,
                sigmoid,
                num_warps=1,
                enable_fp_fusion=False,
            )
            plan.replay(graph)
            same(y, expected)
            assert plan.packed == (vector and i + 1 >= period)
            if pack_exponents and (i + 1) % period == 0:
                tmp = s.clone()
                plan._restore(tmp, stripe.records)
                same(tmp, ref)
            elif vector and (i + 1) % period == 0:
                want = ref.view(n, 32, 8, 4, 4, 16, 8).permute(0, 1, 2, 5, 4, 6, 3)
                same(s, want.contiguous().view_as(s))
            else:
                same(s, old if (i + 1) % period else ref)
        assert plan.depth == tail
        plan.finish()
        plan.finish()
        same(s, ref)
        assert not plan.packed
        assert plan.depth == 0 and plan.mode == limit and plan.command.item() == limit


def test_extended_bounds(kernel):
    for p, w in ((17, 16), (9, 8), (6, 4), (8, 16.0)):
        with pytest.raises(ValueError), kernel.rust_batch_state(period=p, warps=w):
            pytest.fail("Unsupported shape")
    for p in range(5, 17):
        with kernel.rust_batch_state(period=p, warps=16):
            assert kernel.batch_delta._config.get()[:2] == (p, 16)


def test_vector_modes(kernel):
    for period, warps, flag in [
        (1, 16, True),
        (16, 16, True),
        (8, 16, 1),
        (8, 16, None),
        (8, 8, True),
    ]:
        with (
            pytest.raises(ValueError),
            kernel.rust_batch_state(period=period, warps=warps, vector=flag),
        ):
            pytest.fail("Invalid vector mode")
    with kernel.rust_batch_state(period=8, warps=16, vector=True) as stats:
        assert kernel.batch_delta._config.get() == (8, 16, stats, True)
    assert kernel.batch_delta.plan(None) is None


def test_vector_permutation(same):
    # Include arbitrary payloads. This is a byte permutation only.
    x = torch.arange(16384, dtype=torch.int32).view(128, 128)
    y = x.view(8, 4, 4, 16, 8).permute(0, 3, 2, 4, 1).contiguous().view(-1)
    addr = torch.arange(16384, dtype=torch.int32)
    lane = (addr // 4) % 512
    col = lane // 32 * 8 + lane % 8
    band = lane // 8 % 4
    row = 16 * (addr // 2048) + 4 * (addr % 4) + band
    same(y, row * 128 + col)
    assert torch.unique(y).numel() == x.numel()


def test_exponent_policy(kernel):
    delta = kernel.batch_delta
    for vector, flag in ((False, True), (True, 1), (True, None)):
        with (
            pytest.raises(ValueError),
            kernel.rust_batch_state(
                period=8, warps=16, vector=vector, pack_exponents=flag
            ),
        ):
            pytest.fail("Invalid exponent setting")
    with kernel.rust_batch_state(
        period=8, warps=16, vector=True, pack_exponents=True
    ) as calls:
        assert delta._config.get() == (8, 16, calls, True, True)
    assert delta.plan(None) is None


def _patterns(n, device):
    # In vector order, each warp contains four groups, each covering
    # 8 vectors x 8 lanes x 4 words. Each group gets one header byte.
    dims = (n, 32, 16, 4)
    i = torch.arange(n * 32 * 16 * 4, device=device).view(dims)
    base = i % 241
    raw = i % 7 == 0
    words = torch.randint(0, 2**32, (*dims, 8, 8, 4), device=device, dtype=torch.int64)
    words = (words & 0x87FFFFFF) + (base[..., None, None, None] << 23)
    # Force both ends of all windows, including signed zeros, minimum
    # subnormals, infinities and NaN payloads at the ends of the range.
    words[..., 0, 0, 0] = base << 23
    words[..., 0, 0, 1] = (base << 23) | 0x80000000
    words[..., 7, 0, 0] = (base << 23) | 1
    words[..., 7, 0, 1] = ((base + 15) << 23) | 0x807FFFFF
    words[..., 7, 0, 2] = (base + 15) << 23
    words[..., 7, 0, 3] = ((base + 15) << 23) | 0x80000000
    words[..., 0, 0, 0].masked_fill_(raw, 0)
    words[..., 7, 0, 2].masked_fill_(raw, 0xFF800000)
    assert set(base[~raw].tolist()) == set(range(241))
    normal = (
        words.to(torch.int32)
        .permute(0, 1, 4, 6, 3, 2, 5)
        .contiguous()
        .view(n, 32, 128, 128)
    )
    return normal, words, base, raw


def _expected(words, base, raw):
    shifted = words - (base[..., None, None, None] << 23)
    last = shifted[..., 7, :, :]
    tail = ((last & 0x07FFFFFF) << 1) | (last >> 31)
    result = words.clone()
    for j in range(7):
        fixed = shifted[..., j, :, :] | (((tail >> (4 * j)) & 15) << 27)
        result[..., j, :, :] = torch.where(
            raw[..., None, None], words[..., j, :, :], fixed
        )
    return result.to(torch.int32)


def test_exponent_fixture():
    _, words, base, raw = _patterns(2, "cpu")
    packed = _expected(words, base, raw).long() & 0xFFFFFFFF
    decoded = packed.clone()
    tail = 0
    for j in range(7):
        q = packed[..., j, :, :]
        tail = tail | (((q >> 27) & 15) << (4 * j))
        decoded[..., j, :, :] = (q & 0x87FFFFFF) + (base[..., None, None] << 23)
    decoded[..., 7, :, :] = ((tail >> 1) | ((tail & 1) << 31)) + (
        base[..., None, None] << 23
    )
    assert torch.equal(decoded[~raw], words[~raw])
    assert torch.equal(packed[raw], words[raw])


@pytest.mark.parametrize("suffix", ["", "_w4"], ids=["original", "striped"])
@torch.inference_mode()
def test_exponent_words(gb10, kernel, same, suffix):
    dev = torch.device("cuda", torch.cuda.current_device())
    n = 2
    normal, words, base, raw = _patterns(n, dev)
    s = normal.clone().view(torch.float32)
    records = s.new_empty(7, n, 32, 260)
    ref = records.view(torch.int32).random_().clone()
    funcs = kernel.membership._loaded(dev)
    kernel.membership._launch(
        funcs["batch_delta_pack_e8" + suffix], 32, 512, s, records, rows=n
    )
    # Every byte and every untouched record element is checked independently.
    tags = base.masked_fill(raw, 255).to(torch.uint8).contiguous().view(torch.int32)
    for w in range(16):
        ref[w // 3, :, :, 257 + w % 3] = tags[:, :, w, 0]
    same(records.view(torch.int32), ref)
    data = s.view(torch.int32)
    if suffix:
        # Physical axes: slab, local warp, band, stripe, lane, word.
        got = (
            data.view(n, 32, 8, 4, 4, 4, 8, 4)
            .permute(0, 1, 5, 3, 4, 2, 6, 7)
            .reshape_as(words)
        )
    else:
        got = data.view(n, 32, 8, 16, 4, 8, 4).permute(0, 1, 3, 4, 2, 5, 6)
    want = _expected(words, base, raw)
    same(got[..., :7, :, :], want[..., :7, :, :])
    same(got[raw], want[raw])
    kernel.membership._launch(
        funcs["batch_delta_restore_e8" + suffix], 32, 512, s, records, rows=n
    )
    same(s.view(torch.int32), normal)
    same(records.view(torch.int32), ref)


def test_striped_policy(kernel):
    for p, w, v, e in (
        (8, 4, True, False),
        (8, 4, False, True),
        (8, 4, False, False),
        (7, 4, True, True),
        (8, 8, True, True),
        (8, 4.0, True, True),
        (8, 4, True, 1),
    ):
        with (
            pytest.raises(ValueError),
            kernel.rust_batch_state(period=p, warps=w, vector=v, pack_exponents=e),
        ):
            pytest.fail("Invalid stripe")
    with kernel.rust_batch_state(
        period=8, warps=4, vector=True, pack_exponents=True
    ) as calls:
        assert kernel.batch_delta._config.get() == (8, 4, calls, True, True)
    assert kernel.batch_delta.plan(None) is None


def test_striped_ownership():
    for stripe in range(4):
        touched = set()
        raw = set()
        for tid in range(stripe * 128, stripe * 128 + 128):
            col = tid // 32 * 8 + tid % 8
            for j in range(32):
                raw.add(j * 512 + tid // 8 % 4 * 128 + col)
                touched.add(
                    j // 4 * 2048
                    + tid // 128 * 32
                    + tid % 128 // 8 * 128
                    + tid % 8 * 4
                    + j % 4
                )
        assert (
            raw
            == touched
            == {row * 128 + stripe * 32 + j for row in range(128) for j in range(32)}
        )
