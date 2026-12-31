"""Direct controls for QSA and Gated DeltaNet under the pinned GB10 backend."""

import importlib
from unittest.mock import patch

import pytest
import torch


def _mod(kernel, name):
    return importlib.import_module(f"{kernel.__name__}.{name}")


def _same(x, y):
    assert x.dtype == y.dtype and x.shape == y.shape
    assert torch.equal(
        x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)
    )


def test_nested_ablation(kernel):
    p = _mod(kernel, "prompt")
    with p.observe(attention=False, equations=True) as a:
        assert p._observation.get()[0] is a
        assert p._observation.get()[1] == {
            "attend": False,
            "equations": True,
            "solve": True,
        }
        with p.observe(equations=False) as b:
            assert p._observation.get()[0] is b
            assert not p._observation.get()[1]["solve"]
        assert p._observation.get()[0] is a
    assert p._observation.get() is None


def test_prefetch_scope(kernel, monkeypatch):
    from contextvars import Context

    p = _mod(kernel, "prompt")
    x = torch.zeros((), device="cpu")
    assert p._pipelined.get() is None
    monkeypatch.setattr(p.membership, "_loaded", lambda _: {"attend_prefetch": 17})
    with kernel.pipelined_qsa() as calls:
        assert not calls and Context().run(p._pipelined.get) is None
        monkeypatch.setattr(p, "qualified", lambda name, device: False)
        assert p._full(11, x) == 11 and not calls
        monkeypatch.setattr(p, "qualified", lambda name, device: True)
        with pytest.raises(RuntimeError), kernel.pipelined_qsa(False):
            assert p._full(11, x) == 11
            raise RuntimeError()
        assert p._full(11, x) == 17
        assert calls == {"attend_prefetch": 1}
    assert p._full(11, x) == 11 and p._pipelined.get() is None
    for value in (1, "yes", None):
        with pytest.raises(TypeError), kernel.pipelined_qsa(value):
            pass


@torch.inference_mode()
def test_prefetch_with_reuse(kernel, gb10):
    p = _mod(kernel, "prompt")
    q, k, v, bits = _inputs(2177, "normal")
    selection = p.membership.Membership(bits)
    with kernel.pipelined_qsa() as calls, kernel.reuse_qsa() as history:
        for idx in (None, 2176, 0):
            if idx is not None:
                v[:, :, idx].neg_()
            got = p.attend(q, k, v, selection, layer=3)
            with kernel.pipelined_qsa(False):
                want = p.attend(q, k, v, selection)
            _same(got, want)
        assert [hit.rows for hit in history] == [0, 2176, 0]
        assert calls == {"attend_prefetch": 2}


def _inputs(n, case):
    def get(h):
        x = torch.randn((1, n, h, 256), device="cuda", dtype=torch.bfloat16)
        return x.transpose(1, 2)

    q, k, v = map(get, (16, 2, 2))
    bits = torch.randint(
        -(2**31), 2**31, (n, (n + 127) // 128), device="cuda", dtype=torch.int32
    )
    t = torch.arange(n, device="cuda")
    bits[t, t // 128] |= (1 << ((t // 4) % 32)).int()
    if case == "cancel":
        bits.fill_(-1)
        q.fill_(1.0)
        k.zero_()
        k[..., 0] = torch.linspace(-1710, 40, n, device="cuda")
        v.sign_()
    elif case == "sparse":
        # One live query for a warp's final group. Check all four
        # high bits, tile transitions, and an otherwise empty prefix.
        bits.zero_()
        bits[t, t // 128] |= (1 << ((t // 4) % 32)).int()
        for warp in range(4):
            bits[128 + 31 + warp * 32 :: 128, 0] |= (
                -(2**31) if warp == 3 else 1 << (warp * 8 + 7)
            )
    elif case == "empty":
        bits.zero_()
    elif case == "zero":
        q.mul_(0)
        k.mul_(0)
        v.mul_(0)
    elif case == "huge":
        for x in q, k, v:
            x.sign_().mul_(2**32)
    elif case == "tiny":
        q.mul_(2**-65)
        k.mul_(2**-63)
        v.mul_(2**-123)
    elif case == "strided":
        # Physical storage for the eight KV siblings may be shared.
        k = k[:, :1].expand_as(k)
    return q, k, v, bits


@pytest.mark.parametrize(
    "n,case",
    [
        (2049, "normal"),
        (2050, "empty"),
        (2175, "tiny"),
        (2176, "cancel"),
        (2177, "zero"),
        (2179, "sparse"),
        (2305, "huge"),
        (2817, "strided"),
        (4096, "normal"),
    ],
)
@torch.inference_mode()
def test_prefix_outputs(kernel, gb10, n, case):
    p = _mod(kernel, "prompt")
    base = _mod(kernel, "passage")
    q, k, v, bits = _inputs(n, case)
    selection = p.membership.Membership(bits)
    assert base.eligible(q, k, v, selection)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q,
        k.repeat_interleave(8, 1),
        v.repeat_interleave(8, 1),
        selection.expand(0, n, n),
        scale=0.0625,
    ).transpose(1, 2)
    with p.observe() as calls:
        got = p.attend(q, k, v, selection)
    assert calls == ["attend"]
    _same(got, ref)
    with kernel.pipelined_qsa() as hits:
        _same(p.attend(q, k, v, selection), ref)
    assert hits == {"attend_prefetch": 1}
    with kernel.pipelined_qsa(skip_empty=True) as hits:
        _same(p.attend(q, k, v, selection), ref)
    assert hits == {"attend_sparse": 1}
    with kernel.pipelined_qsa(skip_empty=True, grouped=True) as hits:
        _same(p.attend(q, k, v, selection), ref)
    assert hits == {"attend_grouped": 1}
    with kernel.pipelined_qsa(
        skip_empty=True, grouped=True, channel_blocks=True
    ) as hits:
        _same(p.attend(q, k, v, selection), ref)
    assert hits == {"attend_channels": 1}
    for name in ("attend_bands8", "attend_pairs8"):
        fns = p.membership._loaded(q.device)
        _same(p._attend(p._tile_grid(name, fns[name]), q, k, v, bits), ref)
    for mode in ("bands", "pairs", "auto"):
        with kernel.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles=mode
        ) as tile_calls:
            _same(p.attend(q, k, v, selection), ref)
        which = p._tile_name(q.shape[-2]) if mode == "auto" else "attend_" + mode
        assert tile_calls == {which: 1}
    _same(got, base.prefill(q, k, v, selection))
    with p.observe(attention=False) as calls:
        assert p.attend(q, k, v, selection) is None
    assert not calls
    assert p.attend(q, k, v, bits) is None
    assert p.attend(q, k, v, p.membership.Membership(bits[:-1])) is None


@pytest.mark.parametrize(
    "n,case",
    [
        (2176, "mixed_zero"),
        (2433, "mixed_zero"),
        (4096, "minstep"),
        (6271, "mixed_zero"),
    ],
)
@torch.inference_mode()
def test_omitted_tile_zero_sign(kernel, gb10, n, case):
    # A masked trailing tile still performs an FP32 addition of +0
    # before the BF16 conversion. Both signs are valid in the last tile.
    p = _mod(kernel, "prompt")
    passage = _mod(kernel, "passage")
    q, k, v, bits = _inputs(n, case)
    if case == "mixed_zero":
        v[..., ::2] *= 2.0**-132
        v[..., 1::2] *= 2.0**-126
    else:
        v.copy_(
            (
                torch.randint(
                    -1, 2, v.shape, device=v.device, dtype=torch.int32
                ).float()
                * 2.0**-133
            ).bfloat16()
        )
    bits[:, 0] |= 1
    selection = p.membership.Membership(bits)
    assert passage.eligible(q, k, v, selection)
    ref = passage.prefill(q, k, v, selection)
    if n <= 4096:
        direct = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(8, 1),
            v.repeat_interleave(8, 1),
            selection.expand(0, n, n),
            scale=0.0625,
        ).transpose(1, 2)
        _same(direct, ref)
    # Sanity check that our reference actually distinguishes signed zero.
    if n % 128 == 0:
        assert (ref[:, -128:].view(torch.int16) == -32768).any()
    _same(p.attend(q, k, v, selection), ref)
    with kernel.pipelined_qsa() as calls:
        _same(p.attend(q, k, v, selection), ref)
        assert calls == {"attend_prefetch": 1}
    with kernel.pipelined_qsa(skip_empty=True, grouped=True) as calls:
        _same(p.attend(q, k, v, selection), ref)
        assert calls == {"attend_grouped": 1}
    with kernel.pipelined_qsa(
        skip_empty=True, grouped=True, channel_blocks=True
    ) as calls:
        _same(p.attend(q, k, v, selection), ref)
        assert calls == {"attend_channels": 1}
    for name in ("attend_bands8", "attend_pairs8"):
        fns = p.membership._loaded(q.device)
        _same(p._attend(p._tile_grid(name, fns[name]), q, k, v, bits), ref)
    for mode in ("bands", "pairs", "auto"):
        with kernel.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles=mode
        ) as tile_calls:
            _same(p.attend(q, k, v, selection), ref)
        which = p._tile_name(q.shape[-2]) if mode == "auto" else "attend_" + mode
        assert tile_calls == {which: 1}
    with kernel.reuse_qsa() as log:
        _same(p.attend(q, k, v, selection, layer=3), ref)
        q[:, :, 261, 7] = q[:, :, 261, 7] + 4
        replay = p.attend(q, k, v, selection, layer=3)
        assert [info.rows for info in log] == [0, 256]
    _same(replay, passage.prefill(q, k, v, selection))


@pytest.mark.parametrize("n", [255, 256, 257, 847, 2049, 4096])
@pytest.mark.parametrize("scale", [1.0, 24.0])
@torch.inference_mode()
def test_prepare_and_triangular_solution(kernel, gb10, n, scale):
    p = _mod(kernel, "prompt")
    prepare = _mod(kernel, "prefill")._prepare
    q, k, v = (
        torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16)
        for h in (16, 16, 32)
    )
    g = -torch.rand(1, n, 32, device="cuda") * scale
    b = torch.rand(1, n, 32, device="cuda", dtype=torch.bfloat16)
    v[:, ::7].mul_(0)
    k[:, ::3].mul_(0)
    before = [a.clone() for a in (q, k, v, g, b)]

    def run():
        return prepare(q, k, v, g, b, None)

    with p.observe(equations=False) as seen:
        ref = run()
    assert not seen
    with p.observe(solve=False) as seen:
        partial = run()
    assert seen == (["equations"] if n >= 256 else [])
    with p.observe() as seen:
        full = run()
    assert seen == (["equations", "solve"] if n >= 256 else [])
    for trial in (partial, full):
        assert trial[-1] == ref[-1] == n
        for a, t in zip(trial[:-1], ref[:-1], strict=True):
            _same(a, t)
        for x in trial[2:4]:
            assert x.transpose(-2, -1).is_contiguous()
    for a, t in zip(before, (q, k, v, g, b), strict=True):
        _same(a, t)


@torch.inference_mode()
def test_solves_signed_zero_and_no_reference_replay(kernel, gb10):
    p = _mod(kernel, "prompt")
    shape = (1, 32, 4, 64)
    a = torch.randn(*shape, 64, device="cuda").mul_(0.125).tril_(-1)
    b = torch.randn(*shape, 128, device="cuda")
    c = torch.full_like(b, -0.0)
    c[..., 1::2] = 0.0

    def native(t):
        return torch.linalg.solve_triangular(a, t, upper=False, unitriangular=True)

    expected = native(b), native(c)
    assert p.qualified("solve", a.device)
    with patch.object(
        torch.linalg, "solve_triangular", side_effect=AssertionError("reference replay")
    ):
        for _ in range(2):
            got = p.solve(a, b, c)
            for x, y in zip(got, expected, strict=True):
                _same(x, y)
        assert p.solve(a.transpose(-1, -2), b, c) is None
        assert p.solve(a, b[..., 1:], c) is None


def test_owned_prompt_capture_keeps_other_guards(kernel, monkeypatch):
    p = _mod(kernel, "prompt")
    monkeypatch.setattr(p, "supported", lambda x: True)
    monkeypatch.setattr(p, "qualified", lambda name, device: name != "attend")
    monkeypatch.setattr(
        p.membership, "_loaded", lambda d: {"equations": 11, "solve": 12, "attend": 13}
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = torch.zeros(1)
    assert p._get("solve", x) is None
    with p._capture_equations():
        assert p._get("equations", x) == 11
        assert p._get("solve", x) == 12
        monkeypatch.setattr(p, "qualified", lambda name, device: name != "solve")
        assert p._get("solve", x) is None
        assert p._get("attend", x) is None
    assert p._get("equations", x) is None


def test_sparse_scope(kernel, monkeypatch):
    p = _mod(kernel, "prompt")
    x = torch.zeros((), device="cpu")
    with pytest.raises(TypeError), kernel.pipelined_qsa(skip_empty=1):
        pass
    monkeypatch.setattr(p, "qualified", lambda name, device: True)
    fns = {"attend_prefetch": 2}
    monkeypatch.setattr(p.membership, "_loaded", lambda _: fns)
    with kernel.pipelined_qsa() as old:
        with kernel.pipelined_qsa(skip_empty=True) as new:
            assert p._full(1, x) == 1
            fns["attend_sparse"] = 3
            assert p._full(1, x) == 3
        assert p._full(1, x) == 2
    assert new == {"attend_sparse": 1} and old == {"attend_prefetch": 1}
    assert p._full(1, x) == 1


@pytest.mark.parametrize("n", [2049, 2176, 2271, 3072, 4096, 8191])
@pytest.mark.parametrize("variant", ["one", "tiny", "only_last", "runs"])
@torch.inference_mode()
def test_sparse_panels(kernel, gb10, n, variant):
    p = _mod(kernel, "prompt")
    passage = _mod(kernel, "passage")
    q, k, v, bits = _inputs(n, "normal")
    if variant == "one":
        # One selected row among 32 must retain the corresponding value panel.
        bits.zero_()
        bits[:, 0] = 1
        for i in range(4):
            bits[31 - i :: 32, 1 + i :: 4] = 1 << (i * 8)
    elif variant == "only_last":
        bits.zero_()
        bits[:, -1] = 1
    else:
        bits[:, 1::4] = 0
        bits[:, 2::4] = 0
        bits[:, 3::4] &= 0x00FF00FF
        bits[::31].zero_()
        if variant == "tiny":
            v[..., ::2] *= 2.0**-132
            v[..., 1::2] *= 2.0**-126
    mask = p.membership.Membership(bits)
    assert passage.eligible(q, k, v, mask)
    ref = passage.prefill(q, k, v, mask)
    with kernel.pipelined_qsa(skip_empty=True) as calls:
        _same(p.attend(q, k, v, mask), ref)
    assert calls == {"attend_sparse": 1}
    with kernel.pipelined_qsa(skip_empty=True, grouped=True) as calls:
        _same(p.attend(q, k, v, mask), ref)
    assert calls == {"attend_grouped": 1}
    with kernel.pipelined_qsa(
        skip_empty=True, grouped=True, channel_blocks=True
    ) as calls:
        _same(p.attend(q, k, v, mask), ref)
    assert calls == {"attend_channels": 1}
    for name in ("attend_bands8", "attend_pairs8"):
        fns = p.membership._loaded(q.device)
        _same(p._attend(p._tile_grid(name, fns[name]), q, k, v, bits), ref)
    for mode in ("bands", "pairs", "auto"):
        with kernel.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles=mode
        ) as tile_calls:
            _same(p.attend(q, k, v, mask), ref)
        which = p._tile_name(q.shape[-2]) if mode == "auto" else "attend_" + mode
        assert tile_calls == {which: 1}


def test_grouped_control(kernel, monkeypatch):
    p = _mod(kernel, "prompt")
    x = torch.empty(0)
    fns = {"attend_sparse": 2, "attend_grouped": 3}
    monkeypatch.setattr(p.membership, "_loaded", lambda _: fns)
    monkeypatch.setattr(p, "qualified", lambda name, device: name != "attend_grouped")
    with (
        pytest.raises(ValueError, match="skip_empty"),
        kernel.pipelined_qsa(grouped=True),
    ):
        pass
    with (
        pytest.raises(TypeError, match="boolean"),
        kernel.pipelined_qsa(grouped=1, skip_empty=True),
    ):
        pass
    with kernel.pipelined_qsa(skip_empty=True) as outer:
        with kernel.pipelined_qsa(grouped=True, skip_empty=True, tail=True) as inner:
            assert p._full(1, x) == 1
            monkeypatch.setattr(p, "qualified", lambda name, device: True)
            assert p._full(1, x) == 3
            del fns["attend_grouped"]
            assert p._full(1, x) == 1
            fns["attend_short_tail"] = 4
            assert p._tail(fns, x, 128) == (4, 16)
        assert p._full(1, x) == 2
    assert outer == {"attend_sparse": 1} and inner == {
        "attend_grouped": 1,
        "attend_short_tail": 1,
    }
    assert p._full(1, x) == 1


@torch.inference_mode()
@pytest.mark.parametrize("n", [257, 523])
def test_grouped_raw(kernel, gb10, n):
    # Small direct launches for all four sanitizers. Each bit in an
    # interior or trailing tile can be the only live group of four keys.
    p = _mod(kernel, "prompt")
    q, k, v, bits = _inputs(n, "normal")
    fns = p.membership._loaded(q.device)
    bits.zero_()
    bits[:, 0] = 1
    i = torch.arange(n, device=q.device)
    bits[i, i // 128] |= (1 << ((i // 4) % 32)).int()
    bits[128:256:4, 0] = (1 << torch.arange(32, device=q.device)).int()
    v[..., 1::2] *= 2.0**-128
    ref = p._attend(fns["attend"], q, k, v, bits)
    _same(p._attend(fns["attend_grouped"], q, k, v, bits), ref)
    _same(p._attend(fns["attend_channels"], q, k, v, bits), ref)
    for name in ("attend_bands", "attend_pairs"):
        _same(p._attend(p._tile_grid(name, fns[name]), q, k, v, bits), ref)


def test_channel_block_control(kernel, monkeypatch):
    p = _mod(kernel, "prompt")
    x = torch.empty(0)
    fns = {"attend_grouped": 2, "attend_channels": 3}
    monkeypatch.setattr(p.membership, "_loaded", lambda _: fns)
    monkeypatch.setattr(p, "qualified", lambda name, device: name == "attend_grouped")
    with (
        pytest.raises(ValueError, match="grouped"),
        kernel.pipelined_qsa(skip_empty=True, channel_blocks=True),
    ):
        pass
    with (
        pytest.raises(TypeError, match="boolean"),
        kernel.pipelined_qsa(skip_empty=True, grouped=True, channel_blocks=1),
    ):
        pass
    with kernel.pipelined_qsa(skip_empty=True, grouped=True) as outer:
        with kernel.pipelined_qsa(
            skip_empty=True, grouped=True, channel_blocks=True
        ) as inner:
            assert p._full(1, x) == 1
            monkeypatch.setattr(p, "qualified", lambda name, device: True)
            assert p._full(1, x) == 3
            del fns["attend_channels"]
            assert p._full(1, x) == 1
        assert p._full(1, x) == 2
    assert outer == {"attend_grouped": 1} and inner == {"attend_channels": 1}
    assert p._full(1, x) == 1


def test_tile_control(kernel, monkeypatch):
    p = _mod(kernel, "prompt")
    fns = {"attend_bands": 3, "attend_pairs": 4}
    monkeypatch.setattr(p.membership, "_loaded", lambda _: fns)
    monkeypatch.setattr(p, "qualified", lambda name, device: True)

    def select(n):
        # This internal choice happens only after the usual CUDA, backend
        # and layout gates. No GPU or model is needed for the dispatch test.
        return p._full(1, torch.empty((n, 1)))

    for mode in (False, 0, "", 42, "dynamic"):
        with (
            pytest.raises(ValueError, match="prompt_tiles"),
            kernel.pipelined_qsa(skip_empty=True, grouped=True, prompt_tiles=mode),
        ):
            pass
    with (
        pytest.raises(ValueError, match="grouped"),
        kernel.pipelined_qsa(skip_empty=True, prompt_tiles="auto"),
    ):
        pass
    with (
        pytest.raises(ValueError, match="channel_blocks"),
        kernel.pipelined_qsa(
            skip_empty=True, grouped=True, channel_blocks=True, prompt_tiles="bands"
        ),
    ):
        pass
    with kernel.pipelined_qsa(
        skip_empty=True, grouped=True, prompt_tiles="auto"
    ) as outer:
        assert select(2049) == select(p._PAIR_START - 1) == 3
        assert select(p._PAIR_START) == select(32768) == p._PairTile(4)
        assert p._PAIR_START == 30720
        with kernel.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles="pairs"
        ) as inner:
            assert select(2049) == p._PairTile(4)
        del fns["attend_pairs"]
        assert select(32768) == 1
        monkeypatch.setattr(p, "qualified", lambda name, device: False)
        assert select(2049) == 1
    assert select(2049) == 1
    assert outer == {"attend_bands": 2, "attend_pairs": 2}
    assert inner == {"attend_pairs": 1}


def test_tile_launch_control(kernel, monkeypatch):
    p = _mod(kernel, "prompt")
    launches = []

    def launch(fn, x, threads, *buffers, rows):
        launches.append((fn, x, threads, rows))

    monkeypatch.setattr(p.membership, "_launch", launch)
    monkeypatch.setattr(p, "prep", lambda *args: (torch.empty(1, 384),))
    q = torch.empty((257, 1))
    for name in ("attend_channels", "attend_bands", "attend_pairs"):
        result = p._attend(p._tile_grid(name, 7), q, None, None, None)
        assert result.shape == (1, 257, 16, 256)
    assert launches == [(7, 12, 128, 16), (7, 12, 128, 16), (7, 24, 128, 16)]
