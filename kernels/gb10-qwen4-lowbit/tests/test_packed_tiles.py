"""Test wide packed routing with ordinary, full and sparse routing tables."""

import importlib

import pytest
import torch

import check_ptx


@pytest.mark.parametrize(
    "fmt", ("w2", "w3", "w3_planar", "w3_vector", "w3_roll", "w3_roll_fp32", "p4")
)
@pytest.mark.parametrize("part", ("up", "down"))
def test_packed_pointer_abi(fmt, part):
    name = f"{fmt}_tiles_{part}"
    params = [f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(8)]
    src = f".version 9.0\n.target sm_121\n.address_size 64\n.visible .entry {name}({', '.join(params)}) {{ret;}}\n"
    assert check_ptx.signatures(src) == {name: 8}
    with pytest.raises(ValueError):
        check_ptx.signatures(src.replace(".ptr .align 1 ", "", 1))


@pytest.mark.parametrize("slots", (8, 127, 128, 129, 137, 1032))
def test_wrong_width(kernel, slots):
    w = kernel.microscale.Expert(kernel.checks.PROJECTIONS[0], "meta")
    jobs = torch.empty(slots, 33, dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="17..128"):
        kernel.front._packed_tiles(None, w, jobs, None, None)


@pytest.mark.parametrize("m,k", ((1024, 2048), (2048, 512)))
@pytest.mark.parametrize("bits", (2, 3, 4))
def test_packed_tiles(gb10, same, m, k, bits):
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    if bits == 4:
        mod = gb10.microscale
        w = mod.Expert((256, m, k), dev)
        w.low.random_(-(1 << 31), 1 << 31)
        w.fragment_words = True
    else:
        mod = importlib.import_module(gb10.__name__ + ".w3")
        w = gb10.trellis.Expert((256, m, k), bits, 128, dev, cyclic=True)
        w.low.random_(-32768, 32768)
        w.high.random_(-32768, 32768)
        w.scale.uniform_(-0.5, 0.5)
        w.scale.view(torch.int16).flatten()[:4] = torch.tensor(
            [0, -32768, 1, -32767], device=dev, dtype=torch.int16
        )
        w.column.uniform_(0.25, 1.75)
        mod.transform(w, allow_w2=bits == 2)
    prefix = "p4" if bits == 4 else f"w{bits}"
    name = prefix + ("_tiles_up" if k == 2048 else "_tiles_down")
    for n in (17, 32, 33, 64, 128):
        ids = torch.arange(8, device=dev).repeat(n, 1)
        ids[:, 7] = 255
        for j, span in enumerate(
            (3, 4, 5, 8, 9, 16, 17) if n == 32 else (8, 9, 16, 17, 32, 33)
        ):
            ids[span:, j] = (
                torch.arange(span, max(n, span), device=dev) * 7 + j
            ) % 240 + 8
        x = torch.randn(n if k == 2048 else n * 8, k, dtype=torch.bfloat16, device=dev)
        x[:, 3::47] = -0.0
        expected = mod.project(x, w, ids, gb10.front._gather(binding, ids)).view(
            n, 8, m
        )
        assert torch.isfinite(expected).all()
        for mask in (
            (None, -(1 << 63), -2, 0x1555555555555555, 0x10101) if n == 64 else (None,)
        ):
            live = (
                None
                if mask is None
                else torch.tensor([mask], device=dev, dtype=torch.long)
            )
            jobs = gb10.front._gather(binding, ids, live, tile=32)
            with gb10.front.observe() as ops:
                got = mod.project(x, w, ids, jobs).view(n, 8, m)
            assert ops.count(name) == 1
            active = [j for j in range(n) if mask is None or mask & (1 << j)]
            same(expected[active], got[active])
            dense = gb10.front._compact(binding, jobs)
            actual = mod.project(x, w, ids, dense).view(n, 8, m)
            same(expected[active], actual[active])
            with gb10.front.w3_routes(), gb10.front.observe() as events:
                for plan in (jobs, dense):
                    tuned = mod.project(x, w, ids, plan).view(n, 8, m)
                    assert torch.equal(
                        expected[active].view(torch.int16),
                        tuned[active].view(torch.int16),
                    )
            hit = name.replace("w3_", "w3_planar_")
            assert events.count(hit) == 2
            if bits == 3:
                for kind in ("w3_roll", "w3_roll_fp32"):
                    for warp in (2, 4, 8, 16):
                        cfg = (kind, warp)
                        with (
                            gb10.front.w3_tile_shapes(cfg, cfg),
                            gb10.front.observe() as trace,
                        ):
                            probe = mod.project(x, w, ids, dense).view(n, 8, m)
                        assert trace == [name.replace("w3_", kind + "_")]
                        same(expected[active], probe[active])

        with pytest.raises(ValueError):
            mod.project(x, w, ids, jobs[:, :32].contiguous())
        with pytest.raises(ValueError):
            mod.project(x, w, ids, jobs.long())
        if bits < 4:
            with pytest.raises(ValueError):
                mod.project(
                    x,
                    w,
                    ids,
                    jobs,
                    out=torch.empty(n * 8, m, device=dev, dtype=torch.bfloat16),
                )


def test_route_context(kernel):
    front = kernel.front
    with pytest.raises(ValueError), front.w3_routes(1):
        pass
    assert not front._W3_ROUTES.get()
    with pytest.raises(RuntimeError), front.w3_routes():
        assert front._W3_ROUTES.get()
        with front.w3_routes(False):
            assert not front._W3_ROUTES.get()
        assert front._W3_ROUTES.get()
        raise RuntimeError
    assert not front._W3_ROUTES.get()


def test_route_frequency_and_timing():
    import hashlib
    import struct
    from collections import Counter

    import int8_panel_check as check

    records = []
    for part, copies in check.CASES:
        ids = check.labels(copies)
        assert len(ids) == 1024 and min(ids) >= 0 and max(ids) < 256
        assert set(Counter(ids).values()) == {copies}
        assert all(len(set(ids[i : i + 8])) == 8 for i in range(0, len(ids), 8))
        rec = {
            "layer": 12,
            "part": part,
            "copies": copies,
            "input": "1" * 64,
            "output": {"8": "2" * 64, "32": "2" * 64},
            "router": hashlib.sha256(struct.pack("<1024q", *ids)).hexdigest(),
            "replays": check.REPLAYS,
            "runs": [
                {"tile": tile, "ms": (2.0 if tile == 8 else 1.0)}
                for tile in check.MICRO_ORDER
            ],
        }
        records.append(rec)
    assert all(
        r["speedup"] == 2 and r["wins"] == 6 for r in check.fanout(records).values()
    )
    records[-1]["runs"][3]["tile"] = 32
    with pytest.raises(ValueError, match="timing"):
        check.fanout(records)
    records[-1]["runs"][3]["tile"] = 8
    records[0]["output"]["32"] = "3" * 64
    with pytest.raises(ValueError, match="projection"):
        check.fanout(records)


def test_tile_context(kernel):
    front = kernel.front
    good = ("w3_roll", 4)
    for arg in (
        (),
        False,
        good + (0,),
        [*good],
        ("p4", 4),
        ("w3", 1),
        ("w3", 2.0),
        ("w3", True),
    ):
        with pytest.raises(ValueError), front.w3_tile_shapes(good, arg):
            pass
    with front.w3_tile_shapes(good, good):
        with pytest.raises(RuntimeError), front.w3_tile_shapes(("w3", 8), good):
            raise RuntimeError("test restore")
        assert front._W3_TILE.get() == (good, good)
    assert front._W3_TILE.get() is None
