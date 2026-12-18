"""Compare all 32 live QSA rows and every element of the four mutable caches."""

from types import SimpleNamespace

import pytest
import torch

FIELDS = ("keys", "values", "groups", "tail")
EDGES = (
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    126,
    127,
    128,
    129,
    254,
    255,
    256,
    257,
    511,
    512,
    641,
    1023,
    1024,
    2046,
    2047,
)


def test_panel_slots(kernel):
    cls = kernel.independent.Group
    prefix = kernel.bounded.Prefix("cpu")
    with pytest.raises(ValueError):
        cls((prefix,) * 32, panel=True)
    with pytest.raises(ValueError):
        cls((prefix,), panel=True)
    prefixes = [object.__new__(kernel.bounded.Prefix) for _ in range(32)]
    for i, p in enumerate(prefixes):
        p.striped = False
        for key in FIELDS:
            setattr(
                p,
                key,
                torch.full(
                    (1, 1, 2048 if key == "keys" else 2), i, dtype=torch.bfloat16
                ),
            )
    with pytest.raises(ValueError):
        cls(prefixes)
    for flags in ({"panel": True, "rust": 1}, {"rust": True}, {"panel": 1}):
        with pytest.raises(ValueError):
            cls(prefixes, **flags)
    group = cls(prefixes, panel=True)
    group.check(prefixes)
    for start in range(0, 32, 8):
        section = group.section(slice(start, start + 8))
        assert section.width == 8
        section.check(prefixes[start : start + 8])
        for key in FIELDS:
            assert getattr(section, key)[0, 0, 0].item() == start
    for span in (slice(1, 9), slice(0, 32), slice(8, 16, 2), slice(32, 40), None):
        with pytest.raises(ValueError):
            group.section(span)
    for wrong in (prefixes[::-1], prefixes[:-1], [prefixes[0]] * 32):
        with pytest.raises(RuntimeError):
            group.check(wrong)
    for key in FIELDS:
        old = getattr(prefixes[7], key)
        setattr(prefixes[7], key, old.clone())
        with pytest.raises(RuntimeError):
            group.check(prefixes)
        setattr(prefixes[7], key, old)
    group.check(prefixes)


def _inputs(device):
    def bf(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    op = SimpleNamespace(
        q_norm=SimpleNamespace(weight=bf(256)),
        k_norm=SimpleNamespace(weight=bf(256)),
        indexer=SimpleNamespace(k_layernorm=SimpleNamespace(weight=bf(128))),
    )
    q, kv, idx = bf(32, 1, 8192), bf(32, 1024), bf(32, 128)
    # Preserve signed zero, a tiny value and a large exponent spread.
    q[0].fill_(-0.0)
    kv[1].mul_(2**-120)
    idx[2].fill_(-0.0)
    q[3].mul_(2**-124)
    angles = (bf(32, 1, 64), bf(32, 1, 64))
    return op, q, kv, idx, angles


@torch.inference_mode()
@pytest.mark.parametrize("rust", [False, True])
def test_panel_replay(gb10, kernel, same, rust):
    dev = torch.device("cuda", torch.cuda.current_device())
    cls = kernel.independent.Group
    cache = [[kernel.bounded.Prefix(dev) for _ in EDGES] for _ in range(2)]
    separate = [cls(cache[0][i : i + 8]) for i in range(0, 32, 8)]
    full = cls(cache[1], panel=True, rust=rust)
    assert full.rust is rust
    if rust:
        with pytest.raises(ValueError):
            full.leading(8)
    pos = torch.tensor(EDGES, device=dev, dtype=torch.long)
    op, q, kv, idx, angles = _inputs(dev)

    def serial():
        out = []
        for i, group in enumerate(separate):
            s = slice(i * 8, (i + 1) * 8)
            out.append(
                group.append(
                    op, q[s], kv[s], idx[s], tuple(a[s] for a in angles), pos[s]
                )
            )
        return torch.cat(out)

    def combined():
        return full.append(op, q, kv, idx, angles, pos)

    def reset():
        for name in FIELDS:
            source = getattr(full, name)
            source.normal_()
            if name in ("keys", "values"):
                future = (
                    torch.arange(2048, device=dev)[None, None, :, None]
                    > pos[:, None, None, None]
                )
                source.masked_fill_(future, float("nan"))
            for section, part in zip(separate, source.split(8), strict=True):
                getattr(section, name).copy_(part)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        reset()
        serial()
        combined()
        a, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(a, stream=side):
            expected = serial()
        with torch.cuda.graph(b, stream=side):
            observed = combined()
        for i in range(3):
            if i:
                for x in (q, kv, idx, *angles):
                    x.normal_()
                pos.copy_(pos.roll(7))
            reset()
            if i % 2:
                b.replay()
                a.replay()
            else:
                a.replay()
                b.replay()
            assert torch.isfinite(observed).all()
            same(expected, observed)
            for field in FIELDS:
                same(
                    torch.cat([getattr(g, field) for g in separate]),
                    getattr(full, field),
                )
            full.check(cache[1])
    torch.cuda.current_stream().wait_stream(side)


@torch.inference_mode()
def test_group_pointers(gb10, kernel):
    api = kernel.independent.grouped
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.zeros(32, 1, 16, 256, device=device, dtype=torch.bfloat16)
    k = x.new_empty((32, 2, 2048, 256))
    pos = torch.zeros(32, device=device, dtype=torch.long)
    assert api.checks.qualified("group_qsa", device)
    shifted = x.new_empty(k.numel() + 1)[1:].view_as(k)
    for q, key, p in (
        (x[:8], k, pos),
        (x, k, pos.int()),
        (x, k, pos[1:]),
        (x, shifted, pos),
        (x, k.transpose(2, 3), pos),
    ):
        with pytest.raises(ValueError):
            api.attend(q, key, k, p)


@torch.inference_mode()
def test_panel_rejects_unqualified(kernel, monkeypatch):
    api = kernel.independent
    with pytest.raises(RuntimeError):
        api.grouped.qualify(torch.empty(1))
    monkeypatch.setattr(api.grouped, "supported", lambda x: True)
    monkeypatch.setattr(api.grouped.checks, "qualified", lambda *args: False)
    with pytest.raises(RuntimeError):
        api.grouped.qualify(torch.empty(1))
