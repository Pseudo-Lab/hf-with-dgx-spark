"""Wide duplicate routing, live holes and evidence for 32-slot MMA jobs."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import batch128_check as check
import generate


@pytest.mark.parametrize("n", list(range(17, 129)))
def test_plan_matches_independent_scan(gb10, n):
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    rows = [
        [
            255,
            0,
            1 if j < 33 else 2,
            3 if j < 17 else 4,
            5 if j < 9 else 6,
            7 if j < 65 else 8,
            9 + j,
            137 + j % 118,
        ]
        for j in range(n)
    ]
    assert gb10.front._matches_slots(binding, dev, rows, tile=32)
    assert gb10.front._matches_slots(binding, dev, rows, tile=32, compact=True)
    if n <= 64:
        for mask in (0, -1, -0x5555555555555556, -(1 << 63), 0x10500403):
            assert gb10.front._matches_slots(binding, dev, rows, mask, tile=32)
            assert gb10.front._matches_slots(
                binding, dev, rows, mask, tile=32, compact=True
            )


@pytest.mark.parametrize("k", (2048, 512))
@pytest.mark.parametrize("vectorized", [False, True])
def test_live_outputs_remain_bit_exact_across_holes(gb10, same, k, vectorized):
    mod = importlib.import_module(gb10.__name__ + ".exponent")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    m = 1024 if k == 2048 else 2048
    weights = torch.randn(9, m, k, device=dev, dtype=torch.bfloat16) * 0.03125
    # Include rare literal exponents and negative zeros.
    weights[:, 1, 31::64] = -0.0
    weights[:, 2, ::8] *= 2**24
    packed = mod.Exponents(weights, binding, vectorized=vectorized)
    ids = torch.arange(8, device=dev).repeat(64, 1)
    ids[::3, 1] = 8
    x = torch.randn(64 if k == 2048 else 512, k, dtype=torch.bfloat16, device=dev)
    reference = packed.project(x, ids).view(64, 8, m)
    for mask in (-(1 << 63), -1, -2, 0x5555555555555555, 0x1FF0, 0x1FFFF, 0x1FFFFFFFF):
        live = torch.tensor([mask], device=dev, dtype=torch.long)
        mapped = gb10.front._gather(binding, ids, live, tile=32)
        active = [j for j in range(64) if mask & (1 << j)]
        result = packed.project(x, ids, mapped=mapped).view(64, 8, m)
        same(reference[active], result[active])
        tight = gb10.front._compact(binding, mapped)
        reduced = packed.project(x, ids, mapped=tight).view(64, 8, m)
        same(reference[active], reduced[active])
    for width in (0, 16, 31, True):
        with pytest.raises(ValueError):
            gb10.front._gather(binding, ids, tile=width)
    with pytest.raises(ValueError):
        gb10.front._gather(binding, ids[:16], tile=32)
    with pytest.raises(ValueError):
        gb10.front._gather(binding, ids.repeat(2, 1), live, tile=32)
    with pytest.raises(ValueError):
        packed.project(x, ids, mapped=mapped[:, :32].contiguous())


@pytest.mark.parametrize("width", (64, 128))
@pytest.mark.parametrize("step", range(4))
def test_expert_tile_trial(width, step):
    fixed = [{"output_sha256": str(i), "prompt": 99} for i in range(128)]
    calls = check.groups(step, tiles=width)
    assert len(calls) == 128 // width
    order = [i for g in calls for i in g]
    assert order == list(range(128))[:: 1 if step < 2 else -1]
    tile = (8, 32, 32, 8)[step]
    prefix = "tiled" if tile == 32 else "exp"
    row = {
        "tile": tile,
        "projections": [prefix + "_up", prefix + "_down"] * 40,
        "step": step,
        "width": width,
        "combined": True,
        "prefill": 8,
        "screened": 8064,
        "groups": [[8] * (width // 8) for group in calls],
        "plans": 640,
        "routed": 640,
        "full": check.ev.fingerprint([fixed[i] for i in order]),
        "peak_bytes": 200,
        "reserved_bytes": 250,
        "setup_s": 1.0,
        "timed": [
            {
                "requests": g,
                "count": 64,
                "output_sha256": list(map(str, g)),
                "ttft_ms": 20.0,
                "total_ms": 99.0,
                "decode_ms": 78.0,
            }
            for g in calls
        ],
    }
    check.check_row(row, fixed, step, 100, tiles=width)
    for change in (
        {"tile": 8 if tile == 32 else 32},
        {"projections": row["projections"][:-1]},
        {"projections": list(reversed(row["projections"]))},
        {"width": 32},
        {"groups": []},
    ):
        with pytest.raises(ValueError):
            check.check_row({**row, **change}, fixed, step, 100, tiles=width)
    with pytest.raises(ValueError):
        check.check_row(row, fixed, step, 100)


def test_conditions_and_variants(kernel):
    args = {
        "expert_tile": 32,
        "batch_size": 128,
        "rust_experts": True,
        "capacity": 2048,
        "mtp": None,
        "dflash": None,
        "engine": "stream",
    }
    generate.grouped_conditions(SimpleNamespace(**args))
    for opts in (
        {"batch_size": 16},
        {"rust_experts": False},
        {"capacity": 4096},
        {"expert_tile": 16},
        {"expert_tile": True},
        {"rust_paired_experts": True},
        {"rust_vector_experts": True},
    ):
        with pytest.raises(ValueError):
            generate.grouped_conditions(SimpleNamespace(**{**args, **opts}))
    batch = importlib.import_module(kernel.__name__ + ".batch")
    for tile in (None, 8.0, True, 16, 33):
        with pytest.raises(ValueError):
            batch.Batch(None, 32, expert_tile=tile)
    with pytest.raises(ValueError):
        batch.Batch(None, 64, combine_experts=False, expert_tile=32)
    for invalid in (1, 32, 128.0, True):
        with pytest.raises(ValueError):
            check.groups(0, tiles=invalid)


def test_probe_counts_and_balancing():
    fixed = [{"id": i} for i in range(128)]
    trace = {"proof": check.ev.fingerprint(fixed), "layers": []}
    for _ in range(40):
        trace["layers"].append(
            {
                "histogram": [128] * 8 + [0] * 248,
                "jobs": {"8": 128, "32": 32},
                "inputs": ["a" * 64] * 3,
                "outputs": ["b" * 64] * 2,
                "us": [
                    [tile, 120 if tile == 8 else 100] for tile in check.REPLAY_ORDER
                ],
            }
        )
    result = check.projection_summary(trace, fixed)
    assert result["speedup"] == 1.2 and result["faster"] == 40
    assert result["bf16_per_method"] == 125829120
    key = trace["layers"][0]
    for k, v in (
        ("us", key["us"][:-1]),
        ("jobs", {"8": 128, "32": 31}),
        ("histogram", [0] * 256),
        ("inputs", ["00"] * 3),
    ):
        old = key[k]
        key[k] = v
        with pytest.raises(ValueError):
            check.projection_summary(trace, fixed)
        key[k] = old
