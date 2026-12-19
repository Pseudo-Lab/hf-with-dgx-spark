"""Verify matched W3 generation on the public Qwen4 FP8 context prompts."""

import argparse
import json
from pathlib import Path
from statistics import median

import cohort_check as cohort
import context_check as ctx
import context_trials as peer
import evidence as ev
import packed_prefill_check as packed
import raw_http_check as base
import retrieval_check
import search_check

OUT = ev.OUT.parent / "staged-context"
SOURCES = (
    base.SOURCE
    | cohort.SOURCE
    | packed.SOURCES
    | {
        "staged_context_check.py",
        "staged_context_run.py",
    }
)
ORDER = ("current", "staged", "staged", "current")
WIDTHS = {"short": (1, 4), "long": (1,)}


def config(band):
    return {
        "profile": base.W3,
        "band": band,
        "capacity": ctx.capacity(band),
        "draft": ctx.policy(ctx.DENSE),
        "depth": 7,
        "bits": [8, 4],
        "settings": ctx.common.settings(base.W3, "rust"),
        "group": 4,
        "column_bytes": packed.COLUMN_BYTES,
        "limit": peer.LIMIT,
        "shared_qo": True,
        "shared_routes": True,
        "thinking": False,
    }


def paths(calls, i, width, mode):
    n = peer.LENGTHS[i]
    size = max(1, min(4, 2048 // n))
    launches = 40 * ((width + size - 1) // size)
    staged = mode == "staged"
    direct = n > 8192 and not staged
    allowed = {"routed"}
    if not direct:
        allowed |= packed.STAGED_OPS | {"w3_one_up"} if staged else packed.OPS[base.W3]
    if staged and n > 8192:
        allowed.add("extended_w3")
    ev.check(
        calls.get("routed") == launches
        and calls.get("extended_w3", 0) == (launches if n > 8192 and staged else 0)
        and calls.keys() <= allowed
        and (
            direct
            or all(
                calls.get("w3_" + ("staged_" if staged else "") + "long_" + side, 0) > 0
                for side in ("up", "down")
            )
        )
        and all(type(x) is int and 0 < x <= launches for x in calls.values()),
        "Changed packed W3 projection path",
    )
    if staged:
        ev.check(
            calls.get("w3_staged_short_up") == calls.get("w3_staged_short_down"),
            "Unpaired short projection",
        )


def timing(row, i, ref, width):
    if width == 1:
        return ctx.sample(row, ref, i, "series")
    ev.check(
        row["width"] == width == 4
        and row["index"] == i
        and row["outputs"] == [ref["output"]] * 4
        and row["caches"] == [ev.fingerprint(ref["cache"])] * 4
        and row["tokens"] == ref["tokens"]
        and type(row["first_ns"]) is type(row["total_ns"]) is int
        and 0 < row["first_ns"] < row["total_ns"],
        "Different C4 output or timing",
    )
    cohort.steps(row["commits"], [ref] * 4, 4, deep=True)
    ev.check(
        all(len(set(s)) == 1 for s in row["commits"]), "Mismatched independent lanes"
    )
    n = ref["tokens"]
    first, wall = row["first_ns"] / 1e9, row["total_ns"] / 1e9
    return {
        "wall_tps": n * 4 / wall,
        "ttft_s": first,
        "decode_tps": (n - 1) / (wall - first),
        "wall_s": wall,
    }


def contrast(group, band, width, proof, stock):
    keys = tuple(ctx.BANDS[band])
    gold = dict(zip(keys, proof, strict=True))
    peer_rows = {(r["index"], r["width"]): r for r in stock["stock"]}
    history = {}
    stats = {i: {k: [] for k in ("current", "staged")} for i in keys}
    ev.check(group["width"] == width and len(group["rounds"]) == 4, "Wrong experiment")
    for index, (name, trial) in enumerate(zip(ORDER, group["rounds"], strict=True)):
        ev.check(trial["mode"] == name, "Wrong execution order")
        if index < 2:
            for i, row in zip(keys, trial["verified"], strict=True):
                ev.check(
                    row["index"] == i
                    and row["proof"] == [ev.fingerprint(gold[i])] * width,
                    "Changed token, logit or cache bits",
                )
                paths(row["calls"], i, width, name)
        else:
            ev.check(trial["verified"] is None, "Unexpected replay proof")
        for i, row in zip(
            keys if index < 2 else keys[::-1], trial["runs"], strict=True
        ):
            values = timing(row, i, gold[i], width)
            path = (
                (row["events"], row["series_blocks"]) if width == 1 else row["commits"]
            )
            ev.check(history.setdefault(i, path) == path, "Different MTP acceptance")
            stats[i][name].append(values)
    result = []
    for i, pair in stats.items():
        a, b = (
            {k: median(u[k] for u in items) for k in items[0]}
            for items in (pair["current"], pair["staged"])
        )
        ref = peer_rows[i, width]
        n = gold[i]["tokens"]
        result.append(
            {
                "index": i,
                "width": width,
                "length": peer.LENGTHS[i],
                "tokens": n,
                "eos": gold[i]["eos"],
                "current": a,
                "staged": b,
                "first_gain": a["ttft_s"] / b["ttft_s"],
                "total_gain": b["wall_tps"] / a["wall_tps"],
                "pairs": [
                    [x["ttft_s"] / y["ttft_s"], y["wall_tps"] / x["wall_tps"]]
                    for x, y in zip(pair["current"], pair["staged"], strict=True)
                ],
                "stock_wall_tps": ref["wall_tps"],
                "thermal": ref["thermal_batches"],
                "wall_ratio": b["wall_tps"] / ref["wall_tps"]
                if n == peer.LIMIT
                else None,
            }
        )
    return result


def audit(d, a, band):
    ref, ctrl, sha = base.identity(a, base.W3)
    retrieval_check.provenance(d, ref, SOURCES, a.git, builds=search_check.BUILDS)
    stock = peer.audit(ev.read(a.peer))
    ctx.inputs(d["prompts"])
    ev.check(
        d["target"] == ev.fingerprint(ctrl["traces"])
        and d["cache"] == sha
        and d["config"] == config(band)
        and d["capacity"] == ctx.capacity(band)
        and d["stock"] == peer.digest(stock)
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and d["peak"] > 0
        and d["groups"].keys() == set(map(str, WIDTHS[band])),
        "Changed target, capacity, weights or peer measurements",
    )
    return {
        "verified": ctx.proofs(d["proof"], band, None),
        "results": [
            row
            for width in WIDTHS[band]
            for row in contrast(d["groups"][str(width)], band, width, d["proof"], stock)
        ],
    }


def options(p):
    ctx.common.q.args(p)
    p.add_argument("--peer", type=Path, default=peer.OUT / "tensorfold.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    options(p)
    a = p.parse_args()
    report = {
        band: audit(ev.read(a.folder / (band + ".json")), a, band) for band in WIDTHS
    }
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == report, "Stale context comparison")
    for band, block in report.items():
        print(band, block["verified"])
        for row in block["results"]:
            print(
                row["length"],
                row["width"],
                row["tokens"],
                *(round(row[k], 4) for k in ("first_gain", "total_gain")),
            )


if __name__ == "__main__":
    main()
