"""Check decode injection with independent, grouped and non-adjacent inputs."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def test_assembly(kernel, same):
    m = import_module(kernel.__name__ + ".row_norm")
    x = torch.arange(48 * 4, dtype=torch.float32).to(torch.bfloat16).view(48, 1, 4)
    first, *parts, last = x.split(8)
    recovered = m.coalesce(parts, 4, x.device)
    assert recovered.data_ptr() == parts[0].data_ptr()
    same(recovered, x[8:40])
    for seq in (
        parts[::-1],
        [first, *parts[1:]],
        [first, last, first, last],
        [v.clone() for v in parts],
    ):
        result = m.coalesce(seq, 4, x.device)
        same(result, torch.cat(seq))
        assert result.data_ptr() != seq[0].data_ptr()
    for wrong in (
        parts[:-1],
        parts + [last],
        [first.float(), *parts[1:]],
        [first[:, :, ::2], *parts[1:]],
        [first.flatten()[1:].new_empty(33)[1:].view_as(first), *parts[1:]],
    ):
        with pytest.raises(ValueError):
            m.coalesce(wrong, 4, x.device)


def reference(x, y, f, w):
    joined = x + (y.unsqueeze(-2) * f.unsqueeze(-1)).flatten(-2)
    rows = joined.float().unflatten(-1, (4, 2048))
    # One prompt per ATen call. A multi-row reduction may use a different tree.
    norm = torch.cat(
        [
            (
                (r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)).flatten(-2)
                * (w.float() + 1)
            ).bfloat16()
            for r in rows.split(1)
        ]
    )
    return joined, norm


def sample(n):
    def make(d):
        return torch.randn((n, 1, d), device="cuda", dtype=torch.bfloat16)

    x, y, f, w = make(8192), make(2048), make(4), make(8192)[0, 0].clone()
    w[::11] = -1
    x[0].fill_(-0.0)
    y[0].fill_(0.0)
    x[1].mul_(2**-126)
    y[1].mul_(2**-129)
    x[2:6].zero_()
    y[2].view(torch.int16).copy_(
        torch.arange(1, 2049, device="cuda").to(torch.int16).view(1, -1)
    )
    y[3:6].view(torch.int16).copy_(
        torch.arange(128, 2176, device="cuda").to(torch.int16).view(1, 1, -1)
    )
    f[2:6] = f.new_tensor(
        [
            [0.5, 0.75, 0.625, 2**-7],
            [0.375, 0.15625, -0.1875, -0.96875],
            [0.501953125, 0.99609375, -0.125, -0.5625],
            [0.625, -0.875, -0.9375, 0.4375],
        ]
    ).view(4, 1, 4)
    x[6].view(4, 2048).copy_(y[6])
    f[6].fill_(-1)
    x[7] *= 2**47
    return x, y, f, w


@pytest.mark.parametrize("n", [32, 64, 96, 128])
@pytest.mark.parametrize("copies", [False, True])
def test_row_graph(gb10, same, n, copies):
    m = import_module(gb10.__name__ + ".row_norm")
    x, y, f, w = sample(n)
    op = SimpleNamespace(hc_norm=SimpleNamespace(weight=w, group_size=2048, eps=1e-6))
    tensors = [x, y, f]
    parts = [tuple(t.clone() if copies else t for t in a.split(8)) for a in tensors]
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        joined, norm = m.project(binding, op, *parts)
    for values in [(x, y, f, w), sample(n)]:
        a, b, c, weight = values
        if weight is not w:
            w.copy_(weight)
            for chunks, src in zip(parts, (a, b, c), strict=True):
                for dst, row in zip(chunks, src.split(8), strict=True):
                    dst.copy_(row)
        g.replay()
        expected, scaled = reference(a, b, c, w)
        same(torch.cat(joined), expected)
        same(norm, scaled)
    op.hc_norm.eps = 1.0e-5
    with pytest.raises(ValueError):
        m.project(binding, op, *parts)
    op.hc_norm.eps = 1.0e-6
    with pytest.raises(ValueError):
        m.project(binding, op, parts[0], parts[1][1:], parts[2])


@pytest.mark.parametrize("n", [32, 64, 128])
@pytest.mark.parametrize("copies", [False, True])
def test_linked_rows(gb10, same, n, copies):
    m = import_module(gb10.__name__ + ".row_norm")
    binding = gb10.front.qualify(torch.device("cuda", torch.cuda.current_device()))
    x, y, f, w = sample(n)
    op = SimpleNamespace(hc_norm=SimpleNamespace(weight=w, group_size=2048, eps=1e-6))
    parts = [tuple(t.clone() if copies else t for t in a.split(16)) for a in (x, y, f)]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        joined, normalized = m.project(binding, op, *parts, tile=16)
    for a, b, c, weight in ((x, y, f, w), sample(n)):
        if weight is not w:
            w.copy_(weight)
            for pieces, data in zip(parts, (a, b, c), strict=True):
                for piece, row in zip(pieces, data.split(16), strict=True):
                    piece.copy_(row)
        g.replay()
        out, norm = reference(a, b, c, w)
        assert len(joined) == n // 16
        same(torch.cat(joined), out)
        same(normalized, norm)


def test_linked_storage(kernel, same):
    m = import_module(kernel.__name__ + ".row_norm")
    buffer = torch.arange(160 * 4).to(torch.bfloat16).view(160, 1, 4)
    pieces = buffer.split(16)
    for count in (2, 4, 8):
        tiles = pieces[1 : 1 + count]
        y = m.coalesce(tiles, 4, buffer.device, tile=16)
        same(y, buffer[16 : 16 + count * 16])
        assert y.data_ptr() == tiles[0].data_ptr()
        for altered in (
            tiles[::-1],
            (tiles[0],) * count,
            (*tiles[:-1], tiles[-1].clone()),
        ):
            copied = m.coalesce(altered, 4, buffer.device, tile=16)
            same(copied, torch.cat(altered))
            assert copied.data_ptr() != altered[0].data_ptr()
    for invalid in (True, 0, 4, 8, 16.0, 32):
        with pytest.raises(ValueError):
            m.coalesce(pieces[:4], 4, buffer.device, tile=invalid)
    with pytest.raises(ValueError):
        m.coalesce(pieces[:3], 4, buffer.device, tile=16)


def test_linked_scope(kernel):
    front = kernel.front
    assert front._LINKED_ROWS.get() is None
    with front.linked_rows("fused"):
        with front.linked_rows("rope"):
            assert front._LINKED_ROWS.get() == "rope"
        assert front._LINKED_ROWS.get() == "fused"
        with pytest.raises(RuntimeError), front.linked_rows(None):
            assert front._LINKED_ROWS.get() is None
            raise RuntimeError("leave")
        assert front._LINKED_ROWS.get() == "fused"
    assert front._LINKED_ROWS.get() is None
    for bad in (True, "fuse", 1, "", {}):
        with pytest.raises(ValueError), front.linked_rows(bad):
            pass


def test_joint_text_positions(gb10, same):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding,
    )

    m = import_module(gb10.__name__ + ".row_norm")
    cfg = SimpleNamespace(
        max_position_embeddings=1048576,
        head_dim=256,
        hidden_size=2048,
        num_attention_heads=16,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    device = torch.device("cuda", torch.cuda.current_device())
    op = Qwen4MoeTextRotaryEmbedding(cfg).to(device).eval()
    m.check_rotary(op, device)
    h = torch.zeros((128, 1, 2048), device=device, dtype=torch.bfloat16)
    for width in (32, 64, 128):
        for start in (0, 2047, 32768 - width):
            offsets = torch.arange(start, start + width, device=device)
            expected = [
                op(h[j : j + 1], v.view(1, 1, 1))
                for j, v in enumerate(offsets.split(1))
            ]
            joint = op(h[:width], offsets.view(1, width, 1))
            for full, tiles in zip(joint, zip(*expected, strict=True), strict=True):
                same(full, torch.cat(tiles))
    with op.register_forward_hook(lambda *_: None), pytest.raises(ValueError):
        m.check_rotary(op, device)
    op.rope_type = "dynamic"
    with pytest.raises(ValueError):
        m.check_rotary(op, device)
