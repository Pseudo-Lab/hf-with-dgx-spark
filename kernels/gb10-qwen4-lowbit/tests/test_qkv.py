"""Linear attention QKV uses one weight layout for verification and prefill."""

import importlib
from types import SimpleNamespace

import pytest
import torch


def qkv(api):
    return importlib.import_module(api.__name__ + ".qkv")


@pytest.mark.parametrize("k", [2048, 4096])
def test_permutation_and_packed_lane_order(kernel, k):
    """Every lane of an exponent tile must consume exactly its assigned columns."""
    mod = qkv(kernel)
    raw = torch.arange(16 * k, dtype=torch.int32).view(16, k)
    packed = mod._shuffle(raw)
    assert torch.equal(mod._undo(packed, k), raw)
    # Reconstruct the addresses read by the expert tile loader, independently
    # of the packing permutation. Lanes 0..15 and 16..31 own neighboring rows.
    segments = k // 1024
    viewed = packed.view(-1, 2, 8, 16, 8, 2, 4, 2)
    values = viewed.permute(0, 3, 4, 1, 2, 6, 5, 7).reshape(-1, 16, 32, 4)
    values = values.view(8, segments, 8, 2, 32, 2, 2)
    # Data::tile emits pair 0 of both halves, then pair 1 of both halves.
    got = values.permute(0, 1, 2, 4, 5, 3, 6).reshape(8, segments, 8, 32, 8)
    expected = raw.view(8, 2, segments, 8, 8, 16).permute(0, 2, 3, 1, 5, 4)
    assert torch.equal(got, expected.reshape_as(got))


def test_guards(kernel):
    mod = qkv(kernel)
    with pytest.raises(ValueError):
        mod.QKV(torch.zeros(1), None)
    with pytest.raises(ValueError):
        mod.select(
            SimpleNamespace(
                model=SimpleNamespace(
                    language_model=SimpleNamespace(
                        layers=[], hyper_connection_mixer=object()
                    )
                )
            )
        )


@pytest.mark.parametrize("vectorized", (False, True))
def test_all_raw_words_and_prompt(gb10, same, vectorized):
    mod = qkv(gb10)
    binding = mod.qualify(torch.device("cuda:0"), vectorized=vectorized)
    raw = torch.full(mod.QKV.shape, 0.015625, dtype=torch.bfloat16, device="cuda")
    raw.view(torch.int16).view(-1)[:65536] = torch.arange(65536, device="cuda").short()
    w = mod.QKV(raw, binding, vectorized=vectorized)
    assert w.tiles.literals.numel() > 0
    same(gb10.kernels.unpack(w), raw)
    assert w.nbytes == sum(t.nbytes for t in w.buffers())


@pytest.mark.parametrize("vectorized", (False, True))
def test_ordered_linear_and_guards(gb10, same, vectorized):
    from contextlib import ExitStack

    mod = qkv(gb10)
    binding = mod.qualify(torch.device("cuda:0"), vectorized=vectorized)
    raw = torch.randn(mod.QKV.shape, device="cuda", dtype=torch.bfloat16) / 64
    raw[:, 1, ::3].zero_()
    packed = mod.QKV(raw, binding, vectorized=vectorized)
    projection = gb10.PackedLinear(packed)
    matrix = raw.view(mod.M, mod.K)
    x = torch.randn(16, 1, mod.K, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([torch.nn.functional.linear(v, matrix) for v in x.split(1)])
    same(projection(x[:1]), expected[:1])
    for n in range(1, 17):
        same(gb10.pairs.project(binding, x[:n], packed), expected[:n])
    prompt = torch.nn.functional.linear(x, matrix)
    same(projection(x), prompt)
    with ExitStack() as stack:
        assert gb10.dense.retain_prefill([projection], stack) == raw.nbytes
        same(projection(x), prompt)
    assert not hasattr(projection, "_gb10_prompt_weight")
    for bad in (x[:0], x.float(), x.cpu(), x[..., :-1], x[::2], x.repeat(2, 1, 1)):
        with pytest.raises(ValueError):
            packed.linear(bad)
    assert projection._storage == projection._signature()
    packed.tiles.high = packed.tiles.high.clone()
    assert projection._storage != projection._signature()
    with pytest.raises(RuntimeError):
        projection(x)


@pytest.mark.parametrize("n", range(2, 17))
def test_qkv_input_words(kernel, n):
    # Start at an odd BF16 offset. Vector loads may never read this
    # directly. Check all live bits and the contents of the extra lanes.
    mod = qkv(kernel)
    width = next(d for d in mod.WARPS if d >= n)
    size = 8 if width in mod.VECTOR else 2
    view = torch.arange(n * mod.K + 1).short()[1:].view(n, mod.K)
    view[0, :3] = torch.tensor([-32768, 32705, 32706], dtype=torch.int16)
    pairs = importlib.import_module(kernel.__name__ + ".pairs")
    words = pairs._pack_words(view.view(torch.bfloat16), n, mod.K, width, size)
    assert words.is_contiguous() and words.data_ptr() % (size * 2) == 0
    assert words.shape == ((width + size - 1) // size, mod.K, size)
    plain = words.view(torch.int16).transpose(1, 2).reshape(-1, mod.K)
    assert torch.equal(plain[:n], view)
    assert torch.count_nonzero(plain[n:]) == 0


@pytest.mark.parametrize(
    "shape", [(1, 2048, 2048), (4, 2048, 4096), (2048, 4096), (2, 2048, 4096)]
)
def test_projection_shape_guard(kernel, shape):
    mod = qkv(kernel)
    with pytest.raises(ValueError, match="Unexpected projection shape"):
        mod.Projection(torch.empty(shape, device="meta"), None)


@pytest.mark.parametrize("name", ["in_proj_z", "q_proj", "out_proj"])
@pytest.mark.parametrize("vectorized", (False, True))
def test_projection_bits(gb10, same, name, vectorized):
    mod = qkv(gb10)
    device = torch.device("cuda:0")
    binding = mod.qualify(device, projections=True, vectorized=vectorized)
    shape = mod.EXTRA[name]
    raw = torch.full(shape, 0.015625, dtype=torch.bfloat16, device=device)
    raw.view(torch.int16).view(-1)[-65536:] = torch.arange(65536, device=device).short()
    packed = mod.Projection(raw, binding, vectorized=vectorized)
    same(gb10.kernels.unpack(packed), raw)
    assert packed.nbytes == sum(t.nbytes for t in packed.buffers())
    assert packed.tiles.literals.numel() > 0


@pytest.mark.parametrize("name", ["in_proj_z", "q_proj", "out_proj"])
@pytest.mark.parametrize("vectorized", (False, True))
def test_attention_projection(gb10, same, name, vectorized):
    from contextlib import ExitStack

    mod = qkv(gb10)
    device = torch.device("cuda:0")
    binding = mod.qualify(device, projections=True, vectorized=vectorized)
    raw = torch.randn(mod.EXTRA[name], dtype=torch.bfloat16, device=device) / 64
    raw[:, 0, ::4].zero_()
    packed = mod.Projection(raw, binding, vectorized=vectorized)
    op = gb10.PackedLinear(packed)
    k = raw.shape[-1]
    matrix = raw.view(-1, k)
    x = torch.randn(16, 1, k, dtype=raw.dtype, device=device)
    original = torch.cat([torch.nn.functional.linear(v, matrix) for v in x.split(1)])
    same(op(x[:1]), original[:1])
    for n in range(1, 17):
        same(gb10.pairs.project(binding, x[:n], packed), original[:n])
    prompt = torch.nn.functional.linear(x, matrix)
    same(op(x), prompt)
    with ExitStack() as stack:
        assert gb10.dense.retain_prefill([op], stack) == raw.nbytes
        same(op(x), prompt)
    for bad in (x[:0], x.cpu(), x.float(), x[..., :-1], x[::2], x.repeat(2, 1, 1)):
        with pytest.raises(ValueError):
            packed.linear(bad)
    if name != "in_proj_z":
        with pytest.raises(ValueError):
            mod.joint(x, packed, packed)
        return
    base = torch.randn(mod.QKV.shape, dtype=raw.dtype, device=device) / 64
    base[:, 3, ::3].zero_()
    weight = mod.QKV(base, binding, vectorized=vectorized)
    expected = torch.cat(
        [torch.nn.functional.linear(v, base.view(mod.M, k)) for v in x.split(1)]
    )
    for n in range(1, 17):
        a, b = mod.joint(x[:n], weight, packed)
        assert a.is_contiguous() and b.is_contiguous()
        same(a, expected[:n])
        same(b, original[:n])
        # The second matrix starts after the padded first output even
        # when the last input pair contains a single live position.
        width = next(d for d in mod.WARPS if d >= n)
        assert b.data_ptr() - a.data_ptr() == width * mod.M * a.element_size()
    with pytest.raises(ValueError):
        mod.joint(x, weight, weight)
    mismatch = mod.Projection(raw, binding, vectorized=not vectorized)
    with pytest.raises(ValueError):
        mod.joint(x, weight, mismatch)
    with pytest.raises(ValueError):
        mod.joint(x[..., :-1], weight, packed)


def test_shared_mapping_and_dispatch(kernel):
    mod = qkv(kernel)
    assert mod.NAMES.count("attn_out_shared") == 1
    # A warp reads a complete vector of 32 BF16 values. The two halves
    # must see the same pair for the same lane modulo sixteen.
    block = torch.arange(4096).view(4, 8, 4, 32)
    lane = torch.arange(32) % 16
    got = torch.stack([block[..., lane], block[..., lane + 16]], dim=-1)
    prior = block.view(4, 8, 4, 2, 16).transpose(3, 4)
    assert torch.equal(got, torch.cat([prior, prior], dim=3))
    with pytest.raises(ValueError, match="boolean"):
        mod.Projection(torch.empty(1, device="meta"), None, share_input=1)
    calls = []
    funcs = {k: k for k in mod.NAMES}
    tile = SimpleNamespace(
        low=None,
        vectorized=False,
        high=None,
        literals=None,
        binding=(None, funcs, lambda *args: calls.append(args)),
    )
    x = torch.empty(1, 4096, dtype=torch.bfloat16)
    w = SimpleNamespace(shape=(1, 2048, 4096), tiles=tile, share_input=True)
    assert mod._apply(x, w)[0].shape == (1, 2048)
    assert calls[-1][:3] == ("attn_out_shared", 128, 256)
    assert calls[-1][3] is x
    w.share_input = False
    mod._apply(x, w)
    assert calls[-1][:3] == ("attn_out_d1", 512, 64)


@pytest.mark.parametrize("offset", [0, 1, 7])
@pytest.mark.parametrize("vectorized", (False, True))
def test_shared_projection_replay(gb10, same, offset, vectorized):
    mod = qkv(gb10)
    device = torch.device("cuda:0")
    binding = mod.qualify(device, projections=True, vectorized=vectorized)
    gen = torch.Generator(device=device).manual_seed(917)
    raw = (
        torch.randn(1, 2048, 4096, device=device, dtype=torch.bfloat16, generator=gen)
        / 64
    )
    raw[0, ::7, ::3] = 0
    raw[0, 1::16, 1::32] = 2.0**-33
    weights = mod.Projection(raw, binding, vectorized=vectorized)
    assert weights.tiles.literals.numel() > 0
    x = torch.randn(4096 + offset, device=device, dtype=raw.dtype, generator=gen)[
        offset:
    ].view(1, 1, 4096)
    calls = []
    for share in (False, True):
        weights.share_input = share
        weights.linear(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = weights.linear(x)
        calls.append((graph, out))
    for mode in range(3):
        if mode == 1:
            x.normal_(generator=gen)
        elif mode == 2:
            x.fill_(-0.0)
        expected = torch.nn.functional.linear(x.clone(), raw[0])
        for graph, out in calls:
            graph.replay()
            same(out, expected)


@pytest.mark.parametrize("paired", [False, True])
def test_vector_planes(kernel, paired):
    module = qkv(kernel).exponent
    # Four tiles with no repeated words. Distinguish all lane indices,
    # both half tiles, the untouched third plane and the escape words.
    low = torch.arange(4 * 512, dtype=torch.int32).view(-1, 16)
    high = torch.arange(4 * (208 if paired else 224), dtype=torch.int32)
    high = high.view(-1, 416 if paired else 7)
    a, b = module._vectors(low, high, paired=paired)
    assert a.is_contiguous() and b.is_contiguous()
    assert a.shape == (16, 32, 4)
    assert a.data_ptr() % 16 == 0 and b.data_ptr() % 8 == 0
    assert a.numel() == low.numel() and b.shape == high.shape
    assert torch.equal(a.permute(0, 2, 1).reshape_as(low), low)
    stride = 416 if paired else 224
    for row in range(high.numel() // stride):
        base = row * stride
        before = high.flatten()[base : base + stride]
        after = b.flatten()[base : base + stride]
        for h in range(4 if paired else 2):
            offset = h * 96
            for plane in (0, 1):
                assert torch.equal(
                    after[offset + plane : offset + 64 : 2],
                    before[offset + plane * 32 : offset + (plane + 1) * 32],
                )
            assert torch.equal(
                after[offset + 64 : offset + 96], before[offset + 64 : offset + 96]
            )
        end = 384 if paired else 192
        assert torch.equal(after[end:], before[end:])
    assert torch.equal(b.flatten().sort().values, high.flatten())


def test_attention_vector_dispatch(kernel):
    mod = qkv(kernel)
    main = {
        f"{family}_d{width}"
        for family in ("qkv", "attn_in", "attn_out", "vattn_in", "vattn_out")
        for width in (1, 2, 4, 6, 8, 10, 12, 14, 16)
    }
    panel = {
        f"bf16_{layout}{side}128"
        for layout in ("", "compact_", "prepared_")
        for side in ("in", "out")
    }
    narrow = {f"narrow_bf_{i}" for i in (24, 54, 68, 74, 84, 98)}
    names = (
        main | panel | narrow | {"attn_out_shared", "vattn_out_shared", "attn_in_d32"}
    )
    assert set(mod.NAMES) == names
    assert len(mod.NAMES) == len(names) == 60
    calls = []
    tile = SimpleNamespace(
        low=None,
        high=None,
        literals=None,
        vectorized=True,
        binding=(None, {k: k for k in mod.NAMES}, lambda *args: calls.append(args)),
    )
    for shape in ((4, 2048, 2048), (1, 2048, 4096)):
        w = SimpleNamespace(shape=shape, tiles=tile, share_input=True)
        for width in range(1, 17):
            x = torch.randn(width, shape[-1], dtype=torch.bfloat16)
            (y,) = mod._apply(x, w)
            key, blocks, threads, *args = calls[-1]
            d = next(n for n in mod.WARPS if n >= width)
            shared = shape[-1] == 4096 and width == 1
            direction = "in" if shape[-1] == 2048 else "out"
            assert key == ("vattn_out_shared" if shared else f"vattn_{direction}_d{d}")
            assert blocks * threads == 16 * shape[0] * shape[1]
            assert y.size() == (width, shape[0] * shape[1]) and y.is_contiguous()
            assert len(args) == (8 if direction == "in" else 5)
