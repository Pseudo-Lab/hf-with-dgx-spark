"""Validate the parity, timing and negative controls of individual operators."""

import itertools
import math
import statistics as stats
from collections import Counter

from .common import require


def activation_checks(data):
    layers = data["layers"]
    methods = ("triton", "libdevice", "libdevice_fma")
    require(
        data["patterns"] == 65536
        and data["heads"] == 32
        and [r["layer"] for r in layers] == [i for i in range(40) if i % 4 != 3]
        and data["index_bytes"] == 65536 * 4,
        "Gated DeltaNet coverage",
    )
    total = {m: Counter() for m in methods}
    size = data["patterns"] * data["heads"]
    for row in layers:
        require(
            set(row["different"]) == set(methods)
            and row["elements"] == size
            and row["compressed_different"] == 0
            and row["compressed_bytes"] == 13056 * 32 * 4,
            "Compressed coefficients",
        )
        for method, counts in row["different"].items():
            require(
                set(counts) == {"softplus", "g", "decay", "decay_finite_input"}
                and all(0 <= n <= size for n in counts.values())
                and 0 <= counts["decay"] - counts["decay_finite_input"] <= 256 * 32
                and counts["decay_finite_input"] <= (65536 - 256) * 32,
                f"Coefficient alternative {method}",
            )
            total[method].update(counts)
    return {
        "fp32_elements_per_method": size * len(layers),
        "different_elements": {k: dict(c) for k, c in total.items()},
        "full_bytes": 4 * size * len(layers),
        "compressed_bytes": sum(row["compressed_bytes"] for row in layers),
        "index_bytes": data["index_bytes"],
        "compressed_different": 0,
    }


def check_block_sequences(blocks, batched):
    if batched:
        lengths = (
            1,
            2,
            3,
            4,
            5,
            16,
            49,
            64,
            65,
            257,
            847,
            1023,
            2047,
            2049,
            2561,
            3414,
            5121,
        )
        target = {(b, t, True) for b in (2, 3, 4, 8) for t in lengths if b * t <= 10400}
    else:
        lengths = (1, 2, 3, 4, 7, 16, 49, 64, 65, 257, 847, 2049, 2052)
        target = {(1, t, pad) for t in lengths for pad in (False, True)}
    require(
        len(blocks) == len(target)
        and {(r["batch"], r["prefill"], r["padding"]) for r in blocks} == target,
        "Independent cache shapes",
    )
    for row in blocks:
        n, b = row["prefill"], row["batch"]
        ends = [n + j for j in (0, 1, 2, 3, 4, 5, 10)]
        total = b * ends[-1]
        steps = b * len(ends)
        expected = {
            "mix": total * 2048,
            "inject": total * 4,
            "delta": total * 2048,
            "attention": total * 2048,
            "conv": steps * 8192 * 4,
            "recurrent": steps * 32 * 128 * 128,
            "key": b * sum(ends) * 512,
            "value": b * sum(ends) * 512,
            "compressed": b * sum((v + 3) // 4 for v in ends) * 128,
            "tail": steps * 4 * 256,
        }
        require(
            row["steps"] == len(ends)
            and row["different_elements"] == 0
            and row["elements"] == expected,
            f"Cached states for {b} rows, {n} tokens",
        )
    return sum(sum(r["elements"].values()) for r in blocks)


def shared_attention(rows):
    require(
        {(r["tokens"], r["keys"]) for r in rows}
        == {
            (3, 2052),
            (4, 1803),
            (5, 847),
            (8, 32768),
            (49, 2049),
            (64, 8192),
            (847, 847),
            (2048, 2048),
            (8192, 8192),
        },
        "KV sharing shapes",
    )
    for row in rows:
        t, n = row["tokens"], row["keys"]
        require(
            row["enabled"] == (256 <= n <= 1048576 and 2 <= t <= min(512, n // 2))
            and row["bf16_elements"] == 4096 * t
            and row["different_elements"] == 0,
            "Shared KV positions",
        )
    return {
        "enabled_cases": sum(r["enabled"] for r in rows),
        "bf16_elements": sum(r["bf16_elements"] for r in rows),
        "different_elements": 0,
    }


def batch_operators(data):
    stress = data["batch_stress"]
    expected = set()
    for batch in (2, 3, 4, 8):
        lengths = {1, 2, 127, 128, 129, 847, 1024, 1025, 2048, 4096, 8192}
        if batch != 8:
            boundary = min(5120, 10240 // batch)
            lengths.update(
                (
                    boundary,
                    boundary + 1,
                    5120,
                    5121,
                    16384,
                    16385,
                    32768,
                    (1 << 20) // batch,
                )
            )
        expected.update((batch, n) for n in lengths)
    measured = data["batch_attention"]
    require(
        len(stress) == len(expected)
        and {(r["batch"], r["keys"]) for r in stress} == expected
        and {(r["batch"], r["keys"]) for r in measured}
        == set(itertools.product((2, 3, 4, 8), (49, 847, 1024, 2048, 4096, 8192))),
        "Batch attention lengths",
    )
    for row in [*stress, *measured]:
        require(
            row["enabled"] is (row["batch"] != 8 or row["keys"] <= 1024),
            "Batch dispatch",
        )
    for row in stress:
        n = row["keys"]
        require(
            row["cases"] == (64 if n <= 4096 else 12 if n <= 32768 else 3)
            and row["bf16_elements"] == row["batch"] * row["cases"] * 4096
            and row["different_elements"] == 0
            and not row["failed_cases"],
            "Batch SDPA output",
        )
    result = {}
    for key, enabled in (("enabled", True), ("experimental", False)):
        subset = [r for r in stress if r["enabled"] is enabled]
        result[key] = {
            "shapes": len(subset),
            "cases": sum(r["cases"] for r in subset),
            "bf16_elements": sum(r["bf16_elements"] for r in subset),
            "different_elements": 0,
        }
    return result


def controls(data):
    """A matching small example cannot certify a new backend or shape."""
    flash = data["rejected_flash"]
    experts = data["prefill_expert_control"]
    require(
        len(flash) == 4
        and {(r["tokens"], r["keys"]) for r in flash}
        == {(1, 49), (49, 49), (1, 847), (847, 847)}
        and all(
            r["elements"] == r["tokens"] * 4096
            and 0 <= r["different_elements"] <= r["elements"]
            for r in flash
        ),
        "Flash comparison",
    )
    require(
        len(experts) == 18
        and {(r["rows"], r["channels"]) for r in experts}
        == set(itertools.product((1, 2, 8, 16, 17, 31, 32, 48, 64), (2048, 512)))
        and all(
            r["elements"] == r["rows"] * (1024 if r["channels"] == 2048 else 2048)
            and 0 <= r["different_elements"] <= r["elements"]
            for r in experts
        ),
        "Unbatched expert comparison",
    )
    return {
        name: {
            "cases": len(rows),
            "nonidentical_cases": sum(row["different_elements"] > 0 for row in rows),
            "different_elements": sum(row["different_elements"] for row in rows),
        }
        for name, rows in (("flash", flash), ("ordinary_mm", experts))
    }


def operators(data):
    stress = data["stress"]
    lengths = {r["keys"] for r in stress}
    require(
        len(stress) == 47
        and lengths
        == {
            1,
            2,
            7,
            8,
            15,
            16,
            31,
            32,
            49,
            63,
            64,
            127,
            128,
            129,
            254,
            256,
            257,
            383,
            384,
            385,
            513,
            847,
            1024,
            2047,
            2048,
            2049,
            2051,
            2177,
            2213,
            4093,
            4096,
            5119,
            5120,
            5121,
            5250,
            6144,
            8191,
            8192,
            16384,
            32768,
            65536,
            65537,
            131072,
            262144,
            524288,
            1048575,
            1048576,
        },
        "GQA length coverage",
    )
    for row in stress:
        n = row["keys"]
        repeats = 900 if n <= 1024 else 300 if n <= 8192 else 65 if n <= 65536 else 16
        require(
            row["cases"] == repeats
            and not row["failed_cases"]
            and row["different_elements"] == 0
            and row["bf16_elements"] == row["cases"] * 4096,
            "GQA output",
        )
    blocks = data["blocks"]
    block_elements = check_block_sequences(blocks, False)
    batch_elements = check_block_sequences(data["batch_blocks"], True)
    require(
        {r["batch"] for r in data["decay_timings"]} == {1, 2, 3, 4, 8}
        and all(
            r["different_elements"] == 0
            and r["elements"] == r["batch"] * (2048 + 32 * 128 * 128 + 8192 * 4)
            and r["calls_per_batch"] == 32
            for r in data["decay_timings"]
        ),
        "Gated DeltaNet final state",
    )
    require(
        {r["keys"] for r in data["attention"]}
        == {
            49,
            847,
            2048,
            4096,
            5120,
            5121,
            8192,
            32768,
            65536,
            131072,
            262144,
            1048576,
        }
        and {(r["tokens"], r["block"]) for r in data["prefill"]}
        == set(itertools.product((49, 847, 2049), ("linear", "qsa", "mix"))),
        "Timed operator coverage",
    )
    for key, n in (
        ("attention", 12),
        ("prefill", 9),
        ("batch_attention", 24),
        ("shared_attention", 9),
        ("decay_timings", 5),
    ):
        require(len(data[key]) == n, key)
        for r in data[key]:
            pairs = r["batches_us"]
            require(
                len(pairs) == 12
                and r["calls_per_batch"] > 0
                and all(
                    math.isfinite(p[m]) and p[m] > 0
                    for p in pairs
                    for m in ("baseline", "candidate")
                )
                and [p["order"] for p in pairs]
                == [["baseline", "candidate"], ["candidate", "baseline"]] * 6,
                "Incomplete operator timing",
            )
            for mode in ("baseline", "candidate"):
                require(stats.median(p[mode] for p in pairs) == r[mode + "_us"], mode)
            require(
                stats.median(p["baseline"] / p["candidate"] for p in pairs)
                == r["paired_speedup"],
                key,
            )
    return {
        "negative_controls": controls(data),
        "batched": batch_operators(data),
        "lengths": len(lengths),
        "cases": sum(r["cases"] for r in stress),
        "bf16_elements": sum(r["bf16_elements"] for r in stress),
        "block_sequences": len(blocks),
        "block_elements": block_elements,
        "batch_block_sequences": len(data["batch_blocks"]),
        "batch_block_elements": batch_elements,
        "shared_attention": shared_attention(data["shared_attention"]),
        "decay": activation_checks(data["activation"]),
        "different_elements": 0,
    }
