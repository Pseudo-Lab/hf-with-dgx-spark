"""Audit full-vocabulary GB10 prefill and decode against native BF16 scores."""

import argparse
import json
from pathlib import Path
from statistics import median

import adaptive_window_check as window
import context_check as ctx
import context_trials as peer
import evidence as ev
import retrieval_check
import search_check

OUT = peer.OUT.parent / "dense-context"
SOURCES = (
    ctx.SOURCES | window.SOURCES | {"dense_context_check.py", "dense_context_run.py"}
)
MODES = ("current", "attention", "inline", "mixed")
PAIRS = (
    ("current", "attention"),
    ("attention", "inline"),
    ("inline", "mixed"),
    ("current", "mixed"),
)
ORDER = MODES + MODES[::-1]


def policy(band):
    settings = ctx.common.settings(ctx.DENSE, "rust") | {"screen_head": False}
    settings.pop("screen_bits", None)
    return {
        "capacity": ctx.capacity(band),
        "target": ctx.storage(ctx.DENSE),
        "settings": settings,
        "draft": ctx.policy(ctx.DENSE),
        "depth": 7,
        "bits": [8, 4],
        "window": 16,
        "limit": peer.LIMIT,
        "order": list(ORDER),
    }


def expected(i, mode):
    ev.check(mode in MODES, "Unknown attention mode")
    if mode == "current":
        return window.attention.expected(i, "current") | {"mixer": {}}
    return window.expected(
        i,
        {"attention": "gate16", "inline": "inline16", "mixed": "inline-mixer16"}[mode],
    )


def anchor(a, band):
    stock = peer.audit(ev.read(a.control / "tensorfold.json"))
    ref = ev.read(a.control / ctx.name(band, ctx.REFERENCE))
    ctx.validate(ref, a, ctx.REFERENCE, band, stock, None)
    dense = ev.read(a.control / ctx.name(band, ctx.DENSE))
    ctx.validate(dense, a, ctx.DENSE, band, stock, ref)
    return ref, dense


def compare(rounds, keys, ref, dense):
    targets = dict(zip(keys, ref["proof"], strict=True))
    history = {
        row["index"]: (row["events"], row["series_blocks"]) for row in dense["runs"][0]
    }
    values = {i: {mode: [] for mode in MODES} for i in keys}
    for k, (mode, arm) in enumerate(zip(ORDER, rounds, strict=True)):
        ev.check(arm["mode"] == mode, "Changed order")
        for i, row in zip(
            keys if k < len(MODES) else keys[::-1], arm["runs"], strict=True
        ):
            ev.check(
                row["attention"] == expected(i, mode)
                and (row["events"], row["series_blocks"]) == history[i],
                "Changed kernel or proposal history",
            )
            values[i][mode].append(window.sample(row, targets[i], i))
    result = []
    for i, modes in values.items():
        points = {
            mode: {k: median(s[k] for s in samples) for k in samples[0]}
            for mode, samples in modes.items()
        }
        changes = []
        for left, right in PAIRS:
            changes.append(
                {
                    "from": left,
                    "to": right,
                    **window.ratios(points[left], points[right]),
                    "pairs": [
                        window.ratios(x, y)
                        for x, y in zip(modes[left], modes[right], strict=True)
                    ],
                }
            )
        result.append(
            {
                "index": i,
                "length": peer.LENGTHS[i],
                "tokens": targets[i]["tokens"],
                "eos": targets[i]["eos"],
                "times": points,
                "gains": changes,
                "state": window.ledger(history[i][0], 16),
            }
        )
    return result


def audit(d, a, band):
    ref, dense = anchor(a, band)
    base, _, _ = ctx.identities(a, ctx.REFERENCE)
    retrieval_check.provenance(d, base, SOURCES, a.git, builds=search_check.BUILDS)
    ev.check(
        d["config"] == policy(band)
        and d["target"] == ref["target"]
        and d["prompts"] == ref["prompts"] == dense["prompts"]
        and d["reference"] == ref["verified"]
        and d["dense"] == dense["verified"]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and d["prefill_bytes"] == dense["prefill_bytes"]
        and d["capture"] == window.capture("buffer16")
        and d["factor_bytes"] == 30 * 2 * 16 * 32 * 260 * 4
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed BF16 launch or anchor",
    )
    keys = tuple(ctx.BANDS[band])
    ev.check(set(d["checked"]) == set(MODES), "Missing BF16 arm")
    for mode, entries in d["checked"].items():
        for i, gold, entry in zip(keys, ref["proof"], entries, strict=True):
            ev.check(
                entry["index"] == i
                and entry["proof"] == gold
                and entry["attention"] == expected(i, mode),
                "Unexpected prefill path, output or cache",
            )
    rows = compare(d["rounds"], keys, ref, dense)
    total = {}
    for mode in MODES:
        series = [r["times"][mode] for r in rows]
        wall = sum(s["wall_s"] for s in series)
        after = sum(s["after_s"] for s in series)
        n = sum(row["tokens"] for row in rows)
        total[mode] = {
            "first_s": wall - after,
            "wall_s": wall,
            "after_s": after,
            "wall_tps": n / wall,
            "return_tps": (n - len(rows)) / after,
        }
    return {
        "verified": ctx.proofs(ref["proof"], band, None),
        "results": rows,
        "total": total,
    }


def options(p):
    ctx.common.q.args(p)
    p.add_argument("--control", type=Path, default=peer.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    options(p)
    a = p.parse_args()
    result = {
        band: audit(ev.read(a.folder / (band + ".json")), a, band) for band in ctx.BANDS
    }
    out = a.folder / "summary.json"
    if a.write:
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(out) == result, "Stale BF16 comparison")
    for band, group in result.items():
        print(
            band,
            group["verified"],
            *[round(group["total"][m]["wall_tps"], 2) for m in MODES],
        )


if __name__ == "__main__":
    main()
