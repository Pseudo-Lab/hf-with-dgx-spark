"""Compare dynamic exact Rust verification and deferred FP32 updates on Qwen4."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import search_check
import staged_attention_check as attention

staged = attention.staged
peer, ctx = staged.peer, staged.ctx
OUT = staged.OUT.parent / "adaptive-window"
SOURCES = attention.SOURCES | {"adaptive_window_check.py", "adaptive_window_run.py"}
MODES = ("triton", "buffer16", "rust", "buffer12")
ORDER = MODES + MODES[::-1]
LIMITS = {"triton": 0, "rust": 0, "buffer16": 16, "buffer12": 12}


MIX_DIR = staged.OUT.parent / "prompt-mixer"
MIXED = ("gate16", "mixer16")
MIX_LIMITS = dict.fromkeys(MIXED, 16)
INLINE_DIR = staged.OUT.parent / "inline-decay"
FACTORIAL = ("gate16", "inline16", "inline-mixer16", "mixer16")
INLINE = ("inline16", "inline-mixer16")
MIX_KERNEL = ("mixer16", "inline-mixer16")
INLINE_LIMITS = dict.fromkeys(FACTORIAL, 16)


def variants(mixer, inline):
    ev.check(not (mixer and inline), "Select a single experiment")
    return FACTORIAL if inline else MIXED if mixer else MODES


def policy(band, *, mixer=False, inline=False):
    methods = variants(mixer, inline)
    return attention.policy(band, gate=mixer or inline) | {
        "order": list(methods + methods[::-1]),
        "limits": INLINE_LIMITS if inline else MIX_LIMITS if mixer else LIMITS,
    }


def expected(i, mode):
    result = attention.expected(i, "combined")
    if mode in FACTORIAL:
        name = "prompt_mix64" if peer.LENGTHS[i] <= 2048 else "prompt_mix32"
        result["mixer"] = {name: 81} if mode in MIX_KERNEL else {}
    if mode in INLINE:
        result["fusion"] = {"fused_delta_inline": 30}
    return result


def paths(hits, i, mode):
    if mode in FACTORIAL:
        return attention.paths(hits, i, "gate")
    return staged.paths(hits, i, 1, "staged")


def capture(mode):
    ev.check(mode in MODES + FACTORIAL, "Invalid verifier")
    # Two warm-ups and one capture for each width, 30 recurrent layers.
    if mode == "triton":
        return {}
    if mode == "rust":
        return {"verify8": 540, "verify16": 90}
    return {"defer_flex": 720}


def ledger(events, limit):
    """Count one recurrent state per layer, only materializing accepted rows."""
    ev.check(type(limit) is int and limit in (12, 16), "Unexpected watermark")
    used = updates = replayed = rolled = 0
    widths = {}
    for _, k, take, _ in events:
        n = k + 1
        ev.check(
            (2 <= n <= 8 or n == 16) and 0 <= take <= k, "Unexpected committed prefix"
        )
        replayed += used
        if used + n > limit and used:
            used = 0
            rolled += 1
        used += take + 1
        ev.check(used <= 16, "Record bank overflow")
        updates += take + 1
        counts = widths.setdefault(str(n), [0, 0])
        counts[0] += 1
        counts[1] += take + 1
    return {
        "widths": widths,
        "blocks": len(events),
        "accepted": updates,
        "writes": rolled + bool(used),
        "replayed": replayed + used,
        "tail": used,
    }


def sample(row, ref, i):
    s = ctx.sample(row, ref, i, "series")
    # The last token callback can precede final state materialization.
    # Include the synchronized return boundary in the primary decode rate.
    after = (row["total_ns"] - row["first_ns"]) / 1e9
    return s | {
        "after_s": after,
        "return_tps": (ref["tokens"] - 1) / after,
        "finish_us": (row["total_ns"] - row["last_ns"]) / 1e3,
    }


def ratios(x, y):
    return {
        "first": x["ttft_s"] / y["ttft_s"],
        "total": x["wall_s"] / y["wall_s"],
        "decode": x["after_s"] / y["after_s"],
    }


def compare(rows, keys, proof, history, *, mixer=False, inline=False):
    methods = variants(mixer, inline)
    limits = INLINE_LIMITS if inline else MIX_LIMITS if mixer else LIMITS
    gold = dict(zip(keys, proof, strict=True))
    by_case = {i: {mode: [] for mode in methods} for i in keys}
    for j, (mode, arm) in enumerate(zip(methods + methods[::-1], rows, strict=True)):
        ev.check(
            arm["mode"] == mode
            and arm["capture"] == capture(mode)
            and arm["factor_bytes"] == 30 * 2 * 16 * 32 * 260 * 4 * bool(limits[mode]),
            "Changed verifier or state buffer",
        )
        for i, checked in zip(keys, arm["verified"], strict=True):
            ev.check(
                checked["index"] == i
                and checked["proof"] == ev.fingerprint(gold[i])
                and checked["attention"] == expected(i, mode),
                "Different verification or attention path",
            )
            paths(checked["calls"], i, mode)
        for i, row in zip(
            keys if j < len(methods) else keys[::-1], arm["runs"], strict=True
        ):
            rate = sample(row, gold[i], i)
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
        n = gold[i]["tokens"]
        stats = []
        for left, right in (
            (
                ("gate16", "inline16"),
                ("mixer16", "inline-mixer16"),
                ("gate16", "mixer16"),
                ("inline16", "inline-mixer16"),
                ("gate16", "inline-mixer16"),
            )
            if inline
            else (MIXED,)
            if mixer
            else (
                ("triton", "rust"),
                ("triton", "buffer16"),
                ("triton", "buffer12"),
                ("rust", "buffer16"),
                ("rust", "buffer12"),
                ("buffer12", "buffer16"),
            )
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
                "per_layer": {
                    k: ledger(history[i][0], v) for k, v in limits.items() if v
                },
            }
        )
    return result


def durations(rows, *, mixer=False, inline=False):
    result = {}
    for mode in variants(mixer, inline):
        samples = [row["times"][mode] for row in rows]
        wall = sum(v["wall_s"] for v in samples)
        after = sum(v["after_s"] for v in samples)
        n = sum(row["tokens"] for row in rows)
        result[mode] = {
            "first_s": wall - after,
            "wall_s": wall,
            "after_s": after,
            "wall_tps": n / wall,
            "return_tps": (n - len(rows)) / after,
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
        and d["config"]
        == policy(band, mixer=a.prompt_mixer, inline=getattr(a, "inline_decay", False))
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed verifier control",
    )
    previous = control["groups"]["1"]["rounds"][0]["runs"]
    history = {row["index"]: (row["events"], row["series_blocks"]) for row in previous}
    return {
        "verified": ctx.proofs(d["proof"], band, None),
        "results": compare(
            d["rounds"],
            tuple(ctx.BANDS[band]),
            d["proof"],
            history,
            mixer=a.prompt_mixer,
            inline=getattr(a, "inline_decay", False),
        ),
    }


def options(p):
    staged.options(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompt-mixer", action="store_true")
    group.add_argument("--inline-decay", action="store_true")
    p.add_argument("--control", type=Path, default=staged.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    options(p)
    a = p.parse_args()
    a.folder = a.folder or (
        INLINE_DIR if a.inline_decay else MIX_DIR if a.prompt_mixer else OUT
    )
    report = {
        band: audit(ev.read(a.folder / (band + ".json")), a, band) for band in ctx.BANDS
    }
    for section in report.values():
        section["total"] = durations(
            section["results"],
            mixer=a.prompt_mixer,
            inline=getattr(a, "inline_decay", False),
        )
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
                *(
                    round(row["times"][k]["return_tps"], 4)
                    for k in variants(a.prompt_mixer, a.inline_decay)
                ),
            )


if __name__ == "__main__":
    main()
