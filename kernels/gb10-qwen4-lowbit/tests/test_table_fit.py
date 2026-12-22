"""Read the entire representable PLE input range and protect the paired conversion."""

from copy import deepcopy
from importlib import import_module

import pytest
import torch

import table_fit_check as audit


def verify(gb10, same, values):
    prior = gb10.trellis.Table(len(values), 3, values.device)
    after = gb10.trellis.Table(len(values), 3, values.device)
    prior.fill(values, 0, signed_scales=True, rust_table=False)
    after.fill(values, 0, signed_scales=True)
    for key in ("weight", "high", "scale"):
        same(getattr(after, key), getattr(prior, key))


def test_signed_words(gb10, same):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(14821)
    # Both zeros, subnormals, all exponent boundaries and all mantissas.
    mag = torch.arange(0x4281, device=device, dtype=torch.int32)
    bits = torch.cat((mag, mag | 0x8000)).to(torch.int16)
    n = 1024 * 128
    buf = bits.repeat((n + bits.numel() - 1) // bits.numel())[:n]
    for pattern in (buf, buf[torch.randperm(n, generator=gen, device=device)]):
        verify(gb10, same, pattern.view(torch.bfloat16).view(-1, 128))
    for rows in (2, 6, 12, 32, 1026, 4096):
        x = (torch.randn((rows, 128), device=device, generator=gen) * 0.027).bfloat16()
        x[0].zero_()
        x[1].fill_(-0.0)
        verify(gb10, same, x)
    mod = import_module(gb10.__name__ + ".table_fit")
    weights = gb10.trellis.Table(len(x), 3, device)
    with pytest.raises(ValueError, match="shard"):
        weights.fill(x, 0, signed_scales=True, rust_table=1)
    with pytest.raises(ValueError, match="W3"):
        mod.solve(x[::2], weights.scale, weights.centroids)
    with pytest.raises(ValueError, match="W3"):
        mod.solve(x, weights.scale, weights.centroids[:-1])
    x[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        weights.fill(x, 0, signed_scales=True)


def test_table_measurement():
    ctrl = {
        "verified": "payload",
        "model_bytes": 1000,
        "non_expert": "weights",
        "matrices": [{"packed": str(i)} for i in range(80)],
    }
    metadata = {k: "a" * 64 for k in ("weight", "high", "scale")}
    panel = [
        {
            "shard": shard,
            "offset": pos * audit.CHUNK,
            "rows": min(audit.CHUNK, audit.BLOCK - pos * audit.CHUNK),
            "input": "b" * 64,
            "legacy": metadata,
            "rust": metadata.copy(),
            "samples": [3 if mode == "A" else 1 for mode in audit.PANEL],
        }
        for shard, pos in audit.SLICES
    ]
    runs = [
        {
            "mode": mode,
            "seconds": 4 if mode == "A" else 2,
            "model_bytes": 1000,
            "peak": 2000,
            "packed": [str(i) for i in range(80)],
            "non_expert": "weights",
        }
        for mode in audit.ORDER
    ]
    data = {
        "control": "payload",
        "order": audit.ORDER,
        "panel_order": audit.PANEL,
        "full": runs,
        "panel": panel,
    }
    s = audit.review(data, ctrl)
    assert s["values"] == 20_480_458_752
    assert s["full_mean"]["speedup"] == 2
    assert s["sum_of_medians"]["speedup"] == 3
    bad = deepcopy(data)
    bad["panel"][-1]["rust"]["scale"] = "c" * 64
    with pytest.raises(ValueError):
        audit.review(bad, ctrl)
    data["full"][-1]["non_expert"] = "different scale"
    with pytest.raises(ValueError):
        audit.review(data, ctrl)
