"""Check that bounded read-ahead cannot change expert order or reuse stale storage."""

import importlib
from collections import deque
from threading import Event
from types import SimpleNamespace as Obj

import pytest
import torch

import generate


def module(api):
    return importlib.import_module(api.__name__ + ".mapped_pack")


@pytest.mark.parametrize("bad", [0, 1, None, "mmap"])
def test_explicit(kernel, bad):
    with pytest.raises(ValueError, match="mapped_pack"):
        kernel.load_lossless("unused", mapped_pack=bad)


def test_cli_options():
    a = Obj(mapped_pack=True, root="tmp", cached=None, profile="lossless-plus")
    api = Obj(load_lossless=lambda root, **kw: kw)
    assert generate.prepare(api, a) == {
        "rust_pack": True,
        "direct_read": None,
        "mapped_pack": True,
        "dense": "extended",
    }
    for a.profile, a.cached in (("channel4", None), ("lossless-plus", "other")):
        with pytest.raises(ValueError):
            generate.prepare(api, a)


@pytest.mark.parametrize("fail", [False, True])
def test_prefetch_order(kernel, monkeypatch, fail):
    m = module(kernel)
    layers = [Obj(mlp=Obj(experts=i)) for i in range(40)]
    monkeypatch.setattr(m.mapped_grams, "_device", lambda device: None)
    monkeypatch.setattr(m.pack_lossless, "binding", lambda device: None)
    monkeypatch.setattr(m, "_views", lambda *args: deque(range(80)))
    ready = Event()
    encoded = []

    def load(i):
        if i == 0:
            assert ready.wait(5)
        if i == 2:
            ready.set()
        if fail and i == 9:
            raise OSError("prefault failure")
        return i

    def encode(i, device, fns):
        encoded.append(i)
        return i

    monkeypatch.setattr(m, "_populate", load)
    monkeypatch.setattr(m, "_encode", encode)
    monkeypatch.setattr(m, "PackedExperts", lambda i, a, b: (i, a, b))
    with pytest.raises(ValueError):
        m.install(None, None, layers[:-1], None)
    if fail:
        with pytest.raises(OSError, match="prefault failure"):
            m.install(None, None, layers, None)
        assert encoded == list(range(9))
        assert layers[4].mlp.experts == 4
    else:
        m.install(None, None, layers, None)
        assert encoded == list(range(80))
        assert [l.mlp.experts for l in layers] == [
            (i, 2 * i, 2 * i + 1) for i in range(40)
        ]


def matrices(kernel, mp, root):
    from safetensors.torch import save_file

    m = module(kernel)
    mp.setattr(m, "PROJECTIONS", ((1, 256, 256), (1, 64, 256)))
    loader = importlib.import_module(kernel.__name__ + ".loader")
    r = loader._Shards.__new__(loader._Shards)
    data = {
        "0.mlp.experts.gate_up_proj": torch.arange(65536)
        .to(torch.int16)
        .view(torch.bfloat16)
        .view(1, 256, 256),
        "0.mlp.experts.down_proj": torch.ones((1, 64, 256), dtype=torch.bfloat16),
    }
    save_file(data, root / "packed.safetensors")
    r.root = root
    r.files = dict.fromkeys(data, "packed.safetensors")
    r.remaining = set(data)
    views = m._views(r, "", 1)
    assert not r.remaining
    return zip(views, data.values(), strict=True)


def test_mappings(kernel, monkeypatch, tmp_path):
    m = module(kernel)
    for view, source in matrices(kernel, monkeypatch, tmp_path):
        assert m._populate(view) is view
        assert torch.equal(view.view(torch.int16), source.view(torch.int16))
    with pytest.raises(ValueError, match="complete"):
        m._encode(torch.empty(1), None, None)


@pytest.mark.parametrize("pinned", [False, True])
def test_exact_mapped_pack(gb10, monkeypatch, tmp_path, same, pinned):
    m = module(gb10)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.empty(1, device=device)
    m.mapped_grams._device(device)
    fns = m.pack_lossless.binding(device)
    monkeypatch.setattr(m.pack_lossless, "PIECE", 8192)
    with torch.cuda.stream(torch.cuda.Stream()):
        for src, expected in matrices(gb10, monkeypatch, tmp_path):
            packed = m._encode(m._populate(src), device, fns, pinned=pinned)
            raw = expected.to(device)
            ref = m.lossless.encode(raw)
            for k in ("low", "high", "tags", "literals"):
                same(getattr(packed, k), getattr(ref, k))
            same(packed.reference(), raw)
