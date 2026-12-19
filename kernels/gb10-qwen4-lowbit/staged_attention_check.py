"""Two-by-two W3 prefill ablation with identical target and MTP proposals."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import search_check
import staged_context_check as staged

peer, ctx = staged.peer, staged.ctx
OUT = staged.OUT.parent / "staged-attention"
SOURCES = staged.SOURCES | {"staged_attention_check.py", "staged_attention_run.py"}
# One input order followed by its reverse. Both factors vary within each half.
MODES = ("current", "combined", "attention", "staged")
ORDER = MODES + MODES[::-1]
STAGING = ("combined", "staged")
ATTENTION = ("combined", "attention")


def policy(band):
    return staged.config(band) | {
        "group": 1,
        "shared_qo": False,
        "shared_routes": False,
        "order": list(ORDER),
        "attention": [
            "fused_delta_prepare",
            "rust_scan",
            "fused_residual",
            "sparse_values",
        ],
    }


def expected(i, mode):
    ev.check(mode in MODES, "Unexpected arm")
    enable = mode in ATTENTION
    return {
        "scan": {"delta_scan": 30} if enable else {},
        "fusion": {"fused_delta_prepare": 30} if enable else {},
        "qsa": {"attend_sparse": 10} if enable and peer.LENGTHS[i] > 2048 else {},
        "join": {"residual_norm": 79, "consumed": 79} if enable else {},
    }


def ratios(x, y):
    return {"first": x["ttft_s"] / y["ttft_s"], "total": x["wall_s"] / y["wall_s"]}


def compare(rows, keys, proof, stock, history):
    gold = dict(zip(keys, proof, strict=True))
    by_case = {i: {mode: [] for mode in MODES} for i in keys}
    public = {r["index"]: r for r in stock["stock"] if r["width"] == 1}
    for j, (mode, arm) in enumerate(zip(ORDER, rows, strict=True)):
        ev.check(arm["mode"] == mode, "Changed order")
        if j < len(MODES):
            for i, checked in zip(keys, arm["verified"], strict=True):
                ev.check(
                    checked["index"] == i
                    and checked["proof"] == ev.fingerprint(gold[i])
                    and checked["attention"] == expected(i, mode),
                    "Different verification or attention path",
                )
                staged.paths(
                    checked["calls"], i, 1, "staged" if mode in STAGING else "current"
                )
        else:
            ev.check(arm["verified"] is None, "Extra proof")
        for i, row in zip(
            keys if j < len(MODES) else keys[::-1], arm["runs"], strict=True
        ):
            rate = ctx.sample(row, gold[i], i, "series")
            ev.check(
                row["attention"] == expected(i, mode)
                and (row["events"], row["series_blocks"]) == history[i],
                "Changed attention or acceptance",
            )
            by_case[i][mode].append(rate)
    result = []
    for i, modes in by_case.items():
        points = {
            key: {k: median(v[k] for v in vals) for k in vals[0]}
            for key, vals in modes.items()
        }
        ref = public[i]
        n = gold[i]["tokens"]
        stats = []
        for left, right in (
            ("current", "combined"),
            ("current", "attention"),
            ("current", "staged"),
            ("attention", "combined"),
            ("staged", "combined"),
        ):
            pairs = [
                ratios(x, y) for x, y in zip(modes[left], modes[right], strict=True)
            ]
            stats.append(
                {
                    "from": left,
                    "to": right,
                    **ratios(points[left], points[right]),
                    "pairs": pairs,
                }
            )
        result.append(
            {
                "index": i,
                "tokens": n,
                "length": peer.LENGTHS[i],
                "eos": gold[i]["eos"],
                "times": points,
                "gains": stats,
                "stock_wall_tps": ref["wall_tps"],
                "thermal": ref["thermal_batches"],
                "stock_ttft_s": ref["ttft_s"],
                "stock_decode_tps": ref["decode_tps"],
                "ttft_ratio": ref["ttft_s"] / points["combined"]["ttft_s"],
                "decode_ratio": points["combined"]["decode_tps"] / ref["decode_tps"]
                if n == peer.LIMIT
                else None,
                "ratio": points["combined"]["wall_tps"] / ref["wall_tps"]
                if n == peer.LIMIT
                else None,
            }
        )
    return result


def durations(rows):
    # Aggregate on the same matched prompt set, retaining every early exit.
    result = {}
    for mode in MODES:
        durations = [row["times"][mode] for row in rows]
        first = sum(v["ttft_s"] for v in durations)
        wall = sum(v["wall_s"] for v in durations)
        result[mode] = {
            "first_s": first,
            "wall_s": wall,
            "prompt_tps": sum(row["length"] for row in rows) / first,
            "wall_tps": sum(row["tokens"] for row in rows) / wall,
        }
    return result


def anchor(a, band):
    record = ev.read(a.control / (band + ".json"))
    staged.audit(record, a, band)
    return record


def audit(d, a, band):
    control = anchor(a, band)
    ref, _, _ = staged.base.identity(a, staged.base.W3)
    retrieval_check.provenance(d, ref, SOURCES, a.git, builds=search_check.BUILDS)
    ev.check(
        all(
            d[k] == control[k]
            for k in ("target", "cache", "prompts", "capacity", "proof", "stock")
        )
        and d["anchor"] == control["verified"]
        and d["config"] == policy(band)
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed prefill control",
    )
    previous = control["groups"]["1"]["rounds"][0]["runs"]
    history = {row["index"]: (row["events"], row["series_blocks"]) for row in previous}
    return {
        "verified": ctx.proofs(d["proof"], band, None),
        "results": compare(
            d["rounds"],
            tuple(ctx.BANDS[band]),
            d["proof"],
            peer.audit(ev.read(a.peer)),
            history,
        ),
    }


def options(p):
    staged.options(p)
    p.add_argument("--control", type=Path, default=staged.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    options(p)
    a = p.parse_args()
    report = {
        band: audit(ev.read(a.folder / (band + ".json")), a, band) for band in ctx.BANDS
    }
    for section in report.values():
        section["total"] = durations(section["results"])
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == report, "Stale context comparison")
    for band, block in report.items():
        print(band, block["verified"])
        for row in block["results"]:
            print(
                row["length"],
                row["tokens"],
                *(round(row["gains"][0][k], 4) for k in ("first", "total")),
            )


if __name__ == "__main__":
    main()
