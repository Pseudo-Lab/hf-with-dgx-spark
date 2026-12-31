"""The compressed input path must match a restored bmm/grouped_mm on GB10."""

import importlib

import pytest
import torch

import budgets
import evidence
import plans


def test_matched_parity_layout():
    baseline, old = plans.layout("ring-mid", evidence.OUT)
    coded, cost = plans.layout("parity-h16", evidence.OUT)
    assert coded.pop("sign_code") == "h16" and baseline == coded
    assert (
        baseline["closed_search"] and baseline["signed_scales"] and baseline["cyclic"]
    )
    assert baseline["bits"] == [[3, 3]] * 40
    assert cost["model_bytes"] - old["model_bytes"] == 12 * budgets.EXPERTS // 128
    assert cost["model_bytes"] + cost["shared_bytes"] == 27_927_665_696
    assert cost["resident_model_bpw"] < 4 and cost["resident_expert_bpw"] < 4


@pytest.fixture
def modules(kernel):
    return [
        importlib.import_module(kernel.__name__ + "." + k)
        for k in ("parity", "kernels", "model", "checks")
    ]


@pytest.mark.parametrize("scheme", ["e4", "h16"])
@pytest.mark.parametrize("bits", [2, 3])
def test_empty_and_wrong_mapping(modules, bits, scheme):
    parity, ops, _, _ = modules
    for device in ("cpu", "meta"):
        raw = parity.ref.trellis.Expert((1, 16, 512), bits, 128, device, cyclic=True)
        z = parity.Coded.empty(raw, scheme)
        assert z.shape == raw.shape and z.low is raw.low and z.scale is raw.scale
        fmt, g = ops._format(z)
        assert fmt % 32 == bits and 64 <= fmt % 128 < 96 and g == 128
        assert z.bits == bits and z._check() == (1, 16, 512)
        assert z.nbytes == raw.nbytes + 16 * 512 // 128 * (
            12 if scheme == "h16" else 13
        )
    raw = parity.ref.trellis.Expert((1, 16, 512), bits, 128, "cpu", cyclic=True)
    z = parity.Coded.empty(raw, scheme)
    if scheme == "e4":
        aligned = z.projection_args()[3][1]
        assert aligned.dtype == torch.int32 and aligned.nbytes == z.tag.nbytes
        assert aligned.data_ptr() == z.tag.data_ptr()
        z.tag = torch.empty(z.tag.numel() + 1, dtype=torch.uint8)[1:].reshape_as(z.tag)
        with pytest.raises(ValueError, match="Unaligned parity tags"):
            z.projection_args()
    z.base.fragment_words = True
    with pytest.raises(ValueError):
        z.projection_args()
    with pytest.raises(ValueError):
        parity.Coded.empty(raw, scheme)


@pytest.mark.parametrize("scheme", ["e4", "h16"])
@pytest.mark.parametrize("bits", [2, 3])
def test_coded_preflight(gb10, modules, bits, scheme):
    _, _, _, checks = modules
    device = torch.device("cuda", torch.cuda.current_device())
    checks.qualify(device, bits, 128, True, trellis=True, cyclic=True, scheme=scheme)
    flags = [{"trellis": True, "cyclic": False}]
    if bits == 3 and scheme == "h16":
        checks.qualify(
            device,
            bits,
            128,
            True,
            trellis=True,
            cyclic=True,
            fragments=True,
            scheme=scheme,
        )
    else:
        flags.append({"trellis": True, "cyclic": True, "fragments": True})
    for options in flags:
        with pytest.raises(ValueError):
            checks.qualify(device, bits, 128, True, scheme=scheme, **options)


@pytest.mark.parametrize("scheme", ["e4", "h16"])
def test_nested_buffer_replacement(modules, scheme):
    from types import SimpleNamespace

    parity, _, model, _ = modules

    def matrix(k):
        base = parity.ref.trellis.Expert((8, 16, k), 3, 128, "cpu", cyclic=True)
        return parity.Coded.empty(base, scheme)

    m = model.PackedExperts(
        SimpleNamespace(act_fn=None, config=None), matrix(2048), matrix(512)
    )
    assert m._signature() == m._storage
    c = m.down.base.column
    m.down.base.column = c.clone()
    assert m._signature() != m._storage
    m.down.base.column = c
    assert m._signature() == m._storage
    m.up.scheme = "e4" if scheme == "h16" else "h16"
    assert m._signature() != m._storage
    with pytest.raises(ValueError):
        m.up.projection_args()


@pytest.mark.parametrize("scheme", ["e4", "h16"])
@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("k", [2048, 512])
def test_indexed_projection(gb10, modules, same, scheme, bits, k):
    parity, ops, _, _ = modules
    weight = torch.randn(8, 64, k, dtype=torch.bfloat16, device="cuda")
    prior = torch.rand(8, k, dtype=torch.float32, device="cuda")
    base = gb10.trellis.pack(
        weight, bits, 128, prior, signed_scales=True, cyclic=True, closed_search=True
    )
    coded = parity.encode(weight, base, prior, scheme=scheme, modes=3)
    original = coded.reference()
    same(ops.unpack(coded), original)
    ids = torch.tensor([7, 2, 2, 4, 5, 1, 3, 0], device="cuda")
    same(ops.unpack(coded, ids), original[ids])
    same(ops.unpack(coded, ids[:0]), original[:0])
    invalid = torch.tensor([8, -1, 256, 7], device="cuda")
    checked = ops.unpack(coded, invalid)
    same(checked[3], original[7])
    assert (checked[:3] == 0).all()
    with pytest.raises(ValueError, match="Qwen4 expert projection"):
        ops.project(None, coded, ids)
    with pytest.raises(ValueError, match="Qwen4 expert projection"):
        ops.grouped(None, coded, None)


@pytest.mark.parametrize("scheme", ["e4", "h16"])
@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_model_projection(gb10, modules, same, scheme, bits, m, k):
    parity, ops, _, _ = modules
    weight = torch.randn(8, m, k, dtype=torch.bfloat16, device="cuda")
    prior = torch.rand(8, k, dtype=torch.float32, device="cuda")
    base = gb10.trellis.pack(
        weight, bits, 128, prior, signed_scales=True, cyclic=True, closed_search=True
    )
    coded = parity.encode(weight, base, prior, scheme=scheme, modes=3)
    ids = torch.tensor([7, 2, 2, 4, 5, 1, 3, 0], device="cuda")
    original = coded.reference()
    same(ops.unpack(coded), original)
    # Exercise the installed encoder, including repeated expert labels
    # on both sides of a 16-slot boundary, with a separate bmm oracle.
    for count in (1, 2, 3, 12):
        labels = ids.repeat(count)
        x = torch.randn(
            (count if k == 2048 else count * 8, k),
            dtype=torch.bfloat16,
            device="cuda",
        )
        v = x.repeat_interleave(8, 0) if k == 2048 else x
        sort = labels.sort() if count >= 3 else None
        expected = torch.bmm(original[labels], v[:, :, None]).squeeze(-1)
        same(ops.project(x, coded, labels, sort), expected)
