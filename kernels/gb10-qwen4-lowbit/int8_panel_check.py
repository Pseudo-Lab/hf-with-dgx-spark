"""Verify all independent outputs, raw scores and slot caches in paired GPU graphs."""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from statistics import median

import evidence as ev
import holdout
import packed_queue_check as queue
import retrieval_check
import search_check

OUT = ev.OUT.parent / "int8-panel"
SOURCES = queue.SOURCES | {"int8_panel_run.py", "int8_panel_check.py"}
SLOTS = (50, 128)
COUNT = 16
ORDER = (16, 32, 32, 16)
# Mix English and Korean math with KMMLU without using labels, lengths or score margins.
POSITIONS = tuple(n for j in range(32) for n in (3 * j, 250 + j, 3 * j + 1, 350 + j))


def calls(width, tile):
    # 50 = 13 + 13 + 12 + 12. 128 = 8 * 16.
    if tile == 16:
        return []
    ev.check(width in SLOTS and tile == 32, "Unknown panel")
    out = []
    for i in range(40):
        for d in (26, 24) if width == 50 else (32,) * 4:
            prefix = "" if i % 4 == 3 else "z_"
            out += [f"{prefix}panel_i8_2048_{d}", f"panel_i8_4096_{d}"]
    return out


LAYER = 12
REPLAYS = 5
MICRO_ORDER = (8, 32, 32, 8) * 3
CASES = tuple((s, n) for s in ("up", "down") for n in (4, 8, 16, 32, 128))


def labels(copies):
    # A permutation of 256 IDs. Within each position the eight IDs are unique.
    ev.check(copies in (4, 8, 16, 32, 128), "Invalid expert fanout")
    return [(37 * (i % (1024 // copies)) + 13) % 256 for i in range(1024)]


def kernel(profile, part, tile):
    fmt = "w3" if profile == queue.micro.PEER else "p4"
    return fmt + ("_tiles" if tile == 32 else "") + "_" + part


def fanout(rows):
    rates = {}
    inputs = {}
    for (part, n), row in zip(CASES, rows, strict=True):
        golden = hashlib.sha256(struct.pack("<1024q", *labels(n))).hexdigest()
        ev.sha(row["input"])
        ev.sha(row["output"]["8"])
        ev.check(
            row["router"] == golden
            and row["layer"] == LAYER
            and row["part"] == part
            and row["copies"] == n
            and row["input"] == inputs.setdefault(part, row["input"])
            and row["output"]["8"] == row["output"]["32"]
            and row["replays"] == REPLAYS,
            "Changed projection or input",
        )
        times = {8: [], 32: []}
        for r, w in zip(row["runs"], MICRO_ORDER, strict=True):
            ev.check(
                r["tile"] == w
                and type(r["ms"]) is float
                and ev.finite(r["ms"])
                and r["ms"] > 0,
                "Wrong timing",
            )
            times[w].append(r["ms"] * 1000 / REPLAYS)
        left, right = map(median, times.values())
        rates[f"{part}-{n}"] = {
            "base_us": left,
            "tiled_us": right,
            "speedup": left / right,
            "wins": sum(x > y for x, y in zip(*times.values(), strict=True)),
        }
    return rates


def order(experts, *, mixer=False, compact=False):
    if compact:
        ev.check(mixer and not experts, "Compaction requires fixed shared panels")
        return ("shared", "compact", "compact", "shared")
    if mixer:
        ev.check(not experts, "Do not vary two kernels together")
        return ("stripes", "shared", "shared", "stripes")
    return (8, 32, 32, 8) if experts else ORDER


def graph_calls(width, tile, profile=None, *, mixer=False):
    if mixer:
        ev.check(
            profile in queue.PROFILES and tile in ("stripes", "shared", "compact"),
            "Wrong mixer setting",
        )
        normal = graph_calls(width, 32, profile)
        # Two mixer pairs per layer and one for the final 4-stream residual.
        pair = (
            [f"mixer_i8_down{64 if width == 50 else 128}", "mixer_i8_up64"]
            if tile in ("shared", "compact")
            else []
        )
        per = len(normal) // 40
        history = []
        for i in range(40):
            one = normal[i * per : (i + 1) * per]
            routing = ["compact_tiles"] if tile == "compact" else []
            history.extend(pair + one[:-2] + pair + routing + one[-2:])
        return history + pair
    if profile is None:
        return calls(width, tile)
    ev.check(profile in queue.PROFILES and tile in (8, 32), "Wrong expert model")
    prefix = "w3" if profile == queue.micro.PEER else "p4"
    if tile == 32:
        prefix += "_tiles"
    names = calls(width, 32)
    both = []
    for i in range(40):
        step = len(names) // 40
        both.extend(names[i * step : (i + 1) * step])
        both.extend((prefix + "_up", prefix + "_down"))
    return both


def serial(records, labels):
    elements = 0
    for row, i in zip(records, POSITIONS, strict=True):
        n = row["prompt"]
        ev.check(
            type(n) is int
            and 1 <= n <= 2048 - COUNT + 1
            and row["output"] == COUNT
            and row["ids_sha256"] == labels[i]["ids_sha256"]
            and len(row["raw_sha256"]) == len(row["scores_sha256"]) == 1,
            "Wrong serial request",
        )
        for sha in (
            row["prompt_sha256"],
            row["output_sha256"],
            row["raw_sha256"][0],
            row["scores_sha256"][0],
        ):
            ev.sha(sha)
        elements += ev.cache_size(row["state"], n + COUNT - 1)
    return elements


def crossover(runs, slots, records, profile=None, *, mixer=False, compact=False):
    tiles = order(profile is not None and not mixer, mixer=mixer, compact=compact)
    base, alt = tiles[:2]
    rates = {base: [], alt: []}
    for i, (row, tile) in enumerate(zip(runs, tiles, strict=True)):
        idx = list(range(slots))
        if i >= 2:
            idx.reverse()
        gold = [records[j] for j in idx]
        ev.check(
            row["tile"] == tile
            and row["width"] == slots
            and row["prefill"] == queue.GROUP
            and row["calls"] == graph_calls(slots, tile, profile, mixer=mixer)
            and row["order"] == idx
            and row["proof"] == ev.fingerprint(gold)
            and row["outputs"] == [r["output_sha256"] for r in gold],
            "Different graph, slot, logits or timed output",
        )
        first, decode, total = (row[k] for k in ("first_ns", "decode_ns", "total_ns"))
        ev.check(
            all(
                type(v) is int and v > 0
                for v in (first, decode, total, row["setup_ns"], row["peak"])
            )
            and first + decode <= total,
            "Invalid measured interval",
        )
        rates[tile].append((first, decode, total, row["peak"]))
    summary = {}
    for tile, values in rates.items():
        first, decode, total, peak = zip(*values, strict=True)
        summary[str(tile)] = {
            "first_ms": sum(first) / 2e6,
            "decode_tok_s": 2 * slots * (COUNT - 1) * 1e9 / sum(decode),
            "all_tok_s": 2 * slots * COUNT * 1e9 / sum(total),
            "peak": max(peak),
        }
    return {
        "times": summary,
        "decode_gain": summary[str(alt)]["decode_tok_s"]
        / summary[str(base)]["decode_tok_s"],
        "all_gain": summary[str(alt)]["all_tok_s"] / summary[str(base)]["all_tok_s"],
        "by_order": [a[1] / b[1] for a, b in zip(rates[base], rates[alt], strict=True)],
    }


def signed_weights(folder, ref, git):
    import mixer_panel_check as hc

    panel = ev.read(folder / "mixers.json")
    hc.validate(panel, ref, git=git, original=hc.original(True))
    return [x["weights"] for x in panel["layers"]]


def audit(d, refs, profile, git, *, experts=False, mixers=None, compact=False):
    mixer = mixers is not None
    ev.check(not compact or mixer, "Expected shared mixer controls")
    if mixer:
        ev.check(
            not experts and len(mixers) == 81 and d["mixers"] == mixers,
            "Different INT8 mixer weights",
        )
    ev.check(
        d.get("comparison")
        == (
            "compact-jobs"
            if compact
            else "packed-mixer"
            if mixer
            else "packed-tiles"
            if experts
            else None
        ),
        "Different comparison",
    )
    ref, ctrl, answers, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["profile"] == profile == answers["profile"]
        and d["answers"] == answers["verified"]
        and d["cache"] == sha
        and d["control"] == ctrl["verified"]
        and d["traces"] == ev.fingerprint(ctrl["traces"])
        and d["inputs"] == holdout.INPUT_SHA
        and d["positions"] == list(POSITIONS)
        and d["capacity"] == 2048
        and d["count"] == COUNT
        and d["prefill_bytes"] == queue.micro.greedy_check.RESIDENT
        and d["delta_bytes"] == 7864320
        and d["int8_copy_bytes"] == 0
        and type(d["gate_kv_bytes"]) is int
        and d["gate_kv_bytes"] >= 0
        and (d["gate_kv_bytes"] > 0) == (profile == queue.micro.PEER)
        and d["runs"].keys() == {str(w) for w in SLOTS},
        "Changed attention controls",
    )
    return {
        **({"fanout": fanout(d["fanout"])} if experts else {}),
        "unique_inputs": len(POSITIONS),
        "serial_state_elements": serial(d["serial"], answers["results"]),
        "serial_logits": len(POSITIONS) * COUNT * ev.V,
        "serial_tokens": len(POSITIONS) * COUNT,
        "compared_logits": sum(SLOTS) * len(ORDER) * COUNT * ev.V,
        "widths": {
            str(w): crossover(
                d["runs"][str(w)],
                w,
                d["serial"],
                profile if experts or mixer else None,
                mixer=mixer,
                compact=compact,
            )
            for w in SLOTS
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    queue.args(p)
    p.add_argument("folder", nargs="?", type=Path)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--packed-tiles", action="store_true")
    choice.add_argument("--packed-mixer", action="store_true")
    choice.add_argument("--compact-jobs", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    a.folder = a.folder or (
        OUT.parent / "compact-jobs"
        if a.compact_jobs
        else OUT.parent / "packed-mixer"
        if a.packed_mixer
        else OUT.parent / "packed-tiles"
        if a.packed_tiles
        else OUT
    )
    mixers = (
        signed_weights(
            a.panel.parent / "packed-mixer" if a.compact_jobs else a.folder,
            ev.read(a.records / "reference.json"),
            a.git,
        )
        if a.packed_mixer or a.compact_jobs
        else None
    )
    report = {
        k: audit(
            ev.read(a.folder / (k + ".json")),
            queue.references(a, k),
            k,
            a.git,
            experts=a.packed_tiles,
            mixers=mixers,
            compact=a.compact_jobs,
        )
        for k in queue.PROFILES
    }
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dst) == report, "Stale INT8 panel report")
    print(
        "Verified the 50 and 128-slot crossovers against independent full-vocabulary scores"
    )
