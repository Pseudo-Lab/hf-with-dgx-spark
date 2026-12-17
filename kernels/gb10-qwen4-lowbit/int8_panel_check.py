"""Verify all independent outputs, raw scores and slot caches in paired GPU graphs."""

import argparse
import json
from pathlib import Path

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


def crossover(runs, slots, records):
    rates = {16: [], 32: []}
    for i, (row, tile) in enumerate(zip(runs, ORDER, strict=True)):
        idx = list(range(slots))
        if i >= 2:
            idx.reverse()
        gold = [records[j] for j in idx]
        ev.check(
            row["tile"] == tile
            and row["width"] == slots
            and row["prefill"] == queue.GROUP
            and row["calls"] == calls(slots, tile)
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
        "decode_gain": summary["32"]["decode_tok_s"] / summary["16"]["decode_tok_s"],
        "all_gain": summary["32"]["all_tok_s"] / summary["16"]["all_tok_s"],
        "by_order": [a[1] / b[1] for a, b in zip(rates[16], rates[32], strict=True)],
    }


def audit(d, refs, profile, git):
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
        "unique_inputs": len(POSITIONS),
        "serial_state_elements": serial(d["serial"], answers["results"]),
        "serial_logits": len(POSITIONS) * COUNT * ev.V,
        "serial_tokens": len(POSITIONS) * COUNT,
        "compared_logits": sum(SLOTS) * len(ORDER) * COUNT * ev.V,
        "widths": {str(w): crossover(d["runs"][str(w)], w, d["serial"]) for w in SLOTS},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    queue.args(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = {
        k: audit(ev.read(a.folder / (k + ".json")), queue.references(a, k), k, a.git)
        for k in queue.PROFILES
    }
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dst) == report, "Stale INT8 panel report")
    print(
        "Verified the 50 and 128-slot crossovers against independent full-vocabulary scores"
    )
