"""Selector integrity, exact bank counts, direct encoding and CLI dispatch."""

import importlib
import json
from types import SimpleNamespace

import pytest
import torch

import evidence as ev
import expert_widths as widths


def store(kernel):
    return importlib.import_module(kernel.__name__ + ".expert_store")


@pytest.mark.parametrize(
    "mask",
    [[3] * 10240, [0] * 10240, [0] * 10239, [0] * 10239 + [False], [0] * 10239 + [4]],
)
def test_reject_bad_assignment(kernel, mask):
    s = store(kernel)
    with pytest.raises(ValueError):
        s.metadata(mask)
    with pytest.raises(ValueError):
        kernel.load_expert_widths(None, mask)


def test_canonical_two_bit_map(kernel):
    s = store(kernel)
    mask = (0, 1, 2, 3) * 2560
    m = s.metadata(mask)
    assert json.loads(m["layout"])["packed_le"] == "e4" * 2560
    assert s.layout(m) == mask
    for bad in (
        m | {"format": "lossless"},
        m | {"format": False},
        m | {"extra": "1"},
        m | {"layout": m["layout"] + " "},
        m | {"layout": ""},
        m | {"layout": "[]"},
        m | {"layout": m["layout"].replace("e4", "e5", 1)},
        m | {"layout": m["layout"].replace("e4", "", 1)},
        m | {"layout": "0" * 5401},
    ):
        with pytest.raises(ValueError):
            s.layout(bad)


def fake_model(kernel, mask):
    s = store(kernel)
    choices = s.widths(mask)
    layers = []
    stub = SimpleNamespace(act_fn=None, config=None)
    for i in range(40):
        up, down = (
            s.empty(shape, row)
            for shape, row in zip(
                kernel.checks.PROJECTIONS, choices[2 * i : 2 * i + 2], strict=True
            )
        )
        ex = kernel.model.PackedExperts(stub, up, down)
        layers.append(SimpleNamespace(mlp=SimpleNamespace(experts=ex)))
    table = kernel.trellis.Table(kernel.loader.ROWS, 3, "meta")
    layers[1].ple = SimpleNamespace(
        ple_embedding=SimpleNamespace(ngram_embedding=table)
    )
    return SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        _gb10_dense="hybrid",
        training=False,
    )


def test_one_copy_and_preparation_guards(kernel):
    s = store(kernel)
    data = widths.plans(ev.read(ev.OUT.parent / "channel4/weights.json"))
    for item in data["plans"].values():
        mask = item["mask"]
        model = fake_model(kernel, mask)
        assert s.validate(model, mask).type == "meta"
        layers = model.model.language_model.layers
        storage = [w for l in layers for w in (l.mlp.experts.up, l.mlp.experts.down)]
        assert [
            w.nbytes + (1024 if type(w) is s.Split else 0) for w in storage
        ] == item["stats"]["matrix_bytes"]
        p = next(l.mlp.experts for l in layers if type(l.mlp.experts.up) is s.Split)
        with pytest.raises(RuntimeError, match="prepare_"):
            p(None, None, None)
        x = p.up
        ok = x.indices
        x.indices = tuple(reversed(ok))
        with pytest.raises(ValueError):
            s.validate(model, mask)
        x.indices = ok
        s.validate(model, mask)
        x.three.high = x.three.high.clone()
        with pytest.raises(ValueError):
            s.validate(model, mask)


@pytest.mark.parametrize("key", tuple(widths.LIMITS))
def test_driver_selection(kernel, key, tmp_path):
    import generate

    seen = []
    stub = SimpleNamespace(
        load_expert_widths=lambda root, mask: (root, mask),
        save_cache=lambda m, p: seen.append((m, p)),
    )
    args = SimpleNamespace(
        profile=key,
        records=ev.OUT,
        root=tmp_path,
        cached=None,
        save_cache=tmp_path / "test.safetensors",
        engine="auto",
    )
    model = generate.prepare(stub, args)
    layout = json.loads((ev.OUT.parent / "channel4/weights.json").read_text())
    assert model == (args.root, widths.plans(layout)["plans"][key]["mask"])
    assert seen == [(model, args.save_cache)]
    args.engine = "classic"
    with pytest.raises(ValueError):
        generate.prepare(stub, args)


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_padding_keeps_codes_and_removes_unused_storage(gb10, same, m, k):
    s = store(gb10)
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn(8, m, k, device=dev, dtype=torch.bfloat16) * 0.03
    p = torch.rand(8, k, device=dev) + 0.5
    ref = gb10.trellis.pack(
        x, 3, 128, p, signed_scales=True, cyclic=True, closed_search=True
    )
    for indices in ([7], [2, 5, 6], [0, 1, 2, 3, 5, 6, 7]):
        w = s._three(x, p, indices)
        for name in ("low", "high", "scale", "column"):
            got = getattr(w, name)
            same(got, getattr(ref, name)[indices])
            assert got.nbytes == got.untyped_storage().nbytes()
        same(w.bias, ref.bias)
