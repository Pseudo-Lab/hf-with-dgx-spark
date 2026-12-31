"""Long token tiles apply only to a fresh fused BF16 or cyclic W3 projection."""

import pytest
import torch
from test_exponent_stage import pair, routes
from test_staged_prefill import _fused_pair, _routes


@pytest.mark.parametrize("fmt", ["bf16", "w3"])
def test_scoped_tiles(gb10, same, fmt, monkeypatch):
    f = gb10.front
    if fmt == "bf16":
        stage, dev, binding, up, down, act, silu = pair(gb10, 256)
        ctx = stage.enabled(silu)
        label = "exp"
    else:
        dev, binding, cols, up, down, act, silu = _fused_pair(gb10)
        ctx = f._staged_prefill(cols, gate=silu)
        label = "w3"
    with pytest.raises(ValueError), f._projection_rows(96, 96):
        pass

    with ctx:
        with pytest.raises(ValueError), f._projection_rows(True, 96):
            pass
        with (
            pytest.raises(ValueError),
            f.packed_prefill(False),
            f._projection_rows(96, 128),
        ):
            pass
        with pytest.raises(RuntimeError, match="forced"), f._projection_rows(128, 96):
            with pytest.raises(ValueError), f._projection_rows(128, 96):
                pass
            assert f._projection_plan(8191) is None
            assert f._projection_plan(8192).up == 128
            with f.packed_prefill(False):
                assert f._projection_plan(8192) is None
            for key, val in [
                (f._PROMPTS, [1]),
                (f._ROW_CACHE, object()),
                (f._PENDING, []),
                (f._DEVICE_PLAN, True),
            ]:
                saved = key.set(val)
                try:
                    assert f._projection_plan(8192) is None
                finally:
                    key.reset(saved)
            raise RuntimeError("forced")
        assert f._projection_plan(8192) is None

        def forbidden(*args, **kwargs):
            raise AssertionError("Dense baseline called for staged projections")

        monkeypatch.setattr(torch.nn.functional, "grouped_mm", forbidden)
        monkeypatch.setattr(gb10.kernels, "unpack", forbidden)
        for n in (8191, 8192, 8193, 32768):
            ids = routes(dev, n, 256) if fmt == "bf16" else _routes(n, dev)
            x = torch.randn(n, 2048, device=dev, dtype=torch.bfloat16)
            w = torch.randn(n, 8, device=dev).softmax(-1).bfloat16()
            with f.active(binding, ids[:, 0][None]):

                def run(x=x, ids=ids, w=w):
                    return f.routed(x, ids, w, up, down, act)

                ref = run()
                assert ref is not None and torch.isfinite(ref).all()
                for a, b in ((96, 96), (128, 128), (128, 64), (64, 96), (96, 128)):
                    with f._projection_rows(a, b), f.observe() as hits:
                        out = run()
                    same(ref, out)
                    for side, width in (("up", a), ("down", b)):
                        tile = (
                            "fused_long" if n < 8192 or width == 64 else f"rows{width}"
                        )
                        assert hits.count(f"{label}_{tile}_{side}") == 1
                    assert hits.count("extended_w3") == int(fmt == "w3" and n > 8192)
                    assert hits.count("job_transfer") == 1
                with f.observe() as restored:
                    same(run(), ref)
                assert restored.count(label + "_fused_long_up") == 1
                assert restored.count(label + "_fused_long_down") == 1
