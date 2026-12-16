"""Keep proposal counts and exact verifier state separate from expert read sharing."""

import importlib
from types import SimpleNamespace

import pytest

import dash_check as check
import generate


def test_slot_capture_order_and_schedule():
    good = {
        "quad": ["exp_up", "exp_down"] * 80,
        "tiles": ["tiled_up", "tiled_down"] * 80,
    }
    check.captures(good)
    for name in good:
        for bad in (good[name][:-2], good[name][::-1], good["quad"] + good["tiles"]):
            with pytest.raises(ValueError):
                check.captures({**good, name: bad})
    flags = {"wide": True, "series": True, "double": True, "quad": True, "tiles": True}
    assert check.order(False, **flags) == [
        "quad" if k == "A" else "tiles" for k in "ABBABAAB"
    ]
    for key in ("quad", "wide", "double", "series"):
        with pytest.raises(ValueError):
            check.order(False, **{**flags, key: False})
    with pytest.raises(ValueError):
        check.order(True, **flags)
    events = [[7, 7, 7, 0]] * 3 + [[15, 15, 15, 14], [31, 31, 31, 30], [63, 63, 63, 62]]
    n = 1 + sum(e[2] + 1 for e in events)
    assert check.events(events, n, n, "tiles") == check.events(events, n, n, "quad")
    with pytest.raises(ValueError):
        check.events(events[:-2] + events[-1:], n - 32, n, "tiles")


@pytest.mark.parametrize("width", (1, 2, 7, 8, 16, 17, 31, 33, 63, 65, 128))
def test_tile_width_guards(kernel, width):
    target = importlib.import_module(kernel.__name__ + ".target")
    with pytest.raises(ValueError, match="32-slot"):
        target.Block(None, width, (), expert_tile=32)


@pytest.mark.parametrize("tile", (None, 8.0, 32.0, -1, 16, 64, True, 32))
def test_load_mtp_before_cuda(kernel, tile):
    with pytest.raises(ValueError, match="expert_tile"):
        kernel.load_mtp(
            "missing", depth=7, adaptive=True, wide_suffix=True, expert_tile=tile
        )


def test_layout_guards(kernel):
    mod = importlib.import_module(kernel.__name__ + ".batch")
    for a, b in ((False, True), (True, False), (True, True)):
        projection = SimpleNamespace(paired=a, vectorized=b)
        experts = SimpleNamespace(up=projection, down=projection)
        layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts))
        runner = SimpleNamespace(text=SimpleNamespace(layers=[layer]))
        with pytest.raises(ValueError, match="ordinary"):
            mod._tiled_ready(runner)


def test_single_request_conditions():
    args = {
        "batch_size": 1,
        "rust_experts": True,
        "double_suffix": True,
        "capacity": 2048,
        "expert_tile": 32,
        "mtp": "wide",
        "dflash": None,
        "engine": "stream",
    }
    generate.grouped_conditions(SimpleNamespace(**args))
    for opts in (
        {"batch_size": 2},
        {"batch_size": 17},
        {"double_suffix": False},
        {"mtp": None},
        {"mtp": "auto"},
        {"expert_tile": 32.0},
        {"rust_experts": False},
        {"rust_vector_experts": True},
        {"rust_paired_experts": True},
        {"capacity": 4096},
    ):
        with pytest.raises(ValueError):
            generate.grouped_conditions(SimpleNamespace(**{**args, **opts}))


def test_panel_projection_audit():
    flags = {"wide": True, "series": True, "double": True, "quad": True, "panels": True}
    assert check.order(False, **flags) == [
        "tiles" if v == "A" else "panels" for v in "ABBABAAB"
    ]
    with pytest.raises(ValueError):
        check.order(False, **flags, tiles=True)
    for option in ("wide", "series", "double", "quad"):
        with pytest.raises(ValueError):
            check.order(False, **{**flags, option: False})
    pairs = ["tiled_up", "tiled_down"] * 80
    check.panel_capture(pairs)
    for bad in (pairs[:-2], pairs[::-1], pairs + ["exp_up", "exp_down"]):
        with pytest.raises(ValueError):
            check.panel_capture(bad)
    events = [[7, 7, 7, 0]] * 3 + [[15, 15, 15, 14], [31, 31, 31, 30], [63, 63, 12, 62]]
    n = 1 + sum(e[2] + 1 for e in events)
    assert check.events(events, n, n + 51, "panels") == check.events(
        events, n, n + 51, "tiles"
    )
    for mode, expected in (("tiles", 0), ("panels", 112)):
        check.panel_events({"events": events, "wide_projected": expected}, mode)
        for bad in (False, float(expected), expected + 1, 61, 136):
            with pytest.raises(ValueError):
                check.panel_events({"events": events, "wide_projected": bad}, mode)
    # Generated text can have no reusable suffix.
    check.panel_events({"events": events[:3], "wide_projected": 0}, "panels")
