"""Independent controls for a joint Qwen4 expert stream and decoder swaps."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_restore_on_failure(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import checks, microscale, nested, progressive

    monkeypatch.setattr(checks, "supported", lambda d: d.type == "cpu")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    shapes = ((1, 1024, 2048), (1, 2048, 512))
    monkeypatch.setattr(checks, "PROJECTIONS", shapes)
    mlp = SimpleNamespace(act_fn=torch.nn.functional.silu, config=SimpleNamespace())
    blocks, pairs = [], []
    for _ in range(40):
        base = [microscale.Expert(shape, "cpu") for shape in shapes]
        updated = []
        for w in base:
            w.fragment_words = True
            op = progressive.Projection(
                w.shape, 4, w.low.flatten().clone(), torch.zeros(64, dtype=torch.int32)
            )
            for bad in (torch.ones(16, 2), torch.zeros(16, 4).bfloat16()):
                with pytest.raises(ValueError):
                    nested.carrier(op, bad)
            updated.append(nested.carrier(op, torch.ones(16, 2).bfloat16()))
        pairs.append(updated)
        experts = nested.PackedExperts(mlp, *base)
        blocks.append(SimpleNamespace(mlp=SimpleNamespace(experts=experts)))
    text = SimpleNamespace(layers=blocks, embed_tokens=torch.nn.Embedding(1, 1))
    model = SimpleNamespace(training=False, model=SimpleNamespace(language_model=text))
    saved = [layer.mlp.experts for layer in blocks]
    with (
        pytest.raises(ValueError, match="distinct"),
        nested.activate(model, pairs[:-1] + [pairs[0]]),
    ):
        pytest.fail("Duplicate expert storage")
    assert saved == [layer.mlp.experts for layer in blocks]
    with pytest.raises(RuntimeError, match="abort"), nested.activate(model, pairs):
        for layer, expected in zip(blocks, pairs, strict=True):
            experts = layer.mlp.experts
            assert experts._signature() == experts._storage
            assert experts.up.low is expected[0].low
        experts.down.table = experts.down.table.clone()
        assert experts._signature() != experts._storage
        raise RuntimeError("abort")
    assert saved == [layer.mlp.experts for layer in blocks]


@pytest.mark.parametrize("bits", [2, 3])
def test_nonzero_tail(gb10, bits):
    nested = import_module(gb10.__name__ + ".nested")
    mod = nested.progressive
    torch.manual_seed(5678)
    ll = (
        (torch.arange(1, (16 << (bits - 1)) + 1, device="cuda") / 512)
        .bfloat16()
        .view(16, -1)
    )
    compact, wide = [], []
    for m, k in ((1024, 2048), (2048, 512)):
        raw = torch.randint(
            0, 256, (8, m, k // 32, 16), dtype=torch.uint8, device="cuda"
        )
        full = mod.load_prefix(raw, ll.repeat(1, 8 // ll.size(1)), 4)
        op = mod.load_prefix(raw, ll, bits)
        carrier = nested.carrier(full, ll)
        assert carrier.low is full.low
        compact.append(nested.Expert(op))
        wide.append(nested.Expert(carrier))
    x = torch.randn(129, 2048, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(129, 8, device="cuda").argsort(1)
    weights = torch.rand(129, 8, device="cuda").softmax(-1).bfloat16()
    act = torch.nn.functional.silu
    # Check the tail and whole tensor across two different call partitions.
    a = nested.routed(x, ids, weights, *compact, act)
    b = torch.cat(
        [
            nested.routed(*parts, *wide, act)
            for parts in zip(x.split(64), ids.split(64), weights.split(64), strict=True)
        ]
    )
    assert torch.isfinite(a).all() and a.abs().max() > 0
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    with pytest.raises(ValueError):
        nested.routed(x, ids, weights, compact[0], object(), act)

    # The graph calls moe.block rather than PackedExperts.forward. A
    # standard affine format would wrongly assume that Expert has a scale.
    from unittest.mock import patch

    moe = import_module(gb10.__name__ + ".moe")
    patterns = (
        torch.arange(65536, device=x.device, dtype=torch.int32).short().view(x.dtype)
    )
    tables = (act(patterns), patterns.sigmoid(), None)
    for n in (1, 16):
        shared = torch.randn_like(x[:n])
        prob = x[:n, 0].contiguous()
        terms = shared, prob, weights[:n], ids[:n]
        want = a[:n] + prob.sigmoid()[:, None] * shared
        for pair in (compact, wide):
            op = SimpleNamespace(experts=SimpleNamespace(up=pair[0], down=pair[1]))
            with patch.object(moe, "_prepare", return_value=terms):
                got = moe.block(op, x[:n, None], tables, binding=object())
            assert torch.equal(got[:, 0].view(torch.int16), want.view(torch.int16))
            with pytest.raises(ValueError, match="direct serial routes"):
                moe._finish(op, x[:n, None], tables, *terms, object())
            op.experts.up = object()
            with pytest.raises(ValueError, match="direct serial routes"):
                moe._finish(op, x[:n, None], tables, *terms, None)
