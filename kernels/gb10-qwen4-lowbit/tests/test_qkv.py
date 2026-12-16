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


def test_all_raw_words_and_prompt(gb10, same):
    mod = qkv(gb10)
    binding = mod.qualify(torch.device("cuda:0"))
    raw = torch.full(mod.QKV.shape, 0.015625, dtype=torch.bfloat16, device="cuda")
    raw.view(torch.int16).view(-1)[:65536] = torch.arange(65536, device="cuda").short()
    w = mod.QKV(raw, binding)
    assert w.tiles.literals.numel() > 0
    same(gb10.kernels.unpack(w), raw)
    assert w.nbytes == sum(t.nbytes for t in w.buffers())


def test_ordered_linear_and_guards(gb10, same):
    from contextlib import ExitStack

    mod = qkv(gb10)
    binding = mod.qualify(torch.device("cuda:0"))
    raw = torch.randn(mod.QKV.shape, device="cuda", dtype=torch.bfloat16) / 64
    raw[:, 1, ::3].zero_()
    packed = mod.QKV(raw, binding)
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
def test_projection_bits(gb10, same, name):
    mod = qkv(gb10)
    device = torch.device("cuda:0")
    binding = mod.qualify(device, projections=True)
    shape = mod.EXTRA[name]
    raw = torch.full(shape, 0.015625, dtype=torch.bfloat16, device=device)
    raw.view(torch.int16).view(-1)[-65536:] = torch.arange(65536, device=device).short()
    packed = mod.Projection(raw, binding)
    same(gb10.kernels.unpack(packed), raw)
    assert packed.nbytes == sum(t.nbytes for t in packed.buffers())
    assert packed.tiles.literals.numel() > 0


@pytest.mark.parametrize("name", ["in_proj_z", "q_proj", "out_proj"])
def test_attention_projection(gb10, same, name):
    from contextlib import ExitStack

    mod = qkv(gb10)
    device = torch.device("cuda:0")
    binding = mod.qualify(device, projections=True)
    raw = torch.randn(mod.EXTRA[name], dtype=torch.bfloat16, device=device) / 64
    raw[:, 0, ::4].zero_()
    packed = mod.Projection(raw, binding)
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
    weight = mod.QKV(base, binding)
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
    with pytest.raises(ValueError):
        mod.joint(x[..., :-1], weight, packed)
