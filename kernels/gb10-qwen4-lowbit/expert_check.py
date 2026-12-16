"""Audit the lossless expert and packed MTP crossover without importing PyTorch."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import accelerated_summary as history
import block_check as block
import community_summary as community
import evidence as ev
import greedy_check as greedy
import retrieval_check
import search_check

OUT = ev.OUT.parent / "experts"
# The middle two cells share the Rust experts. Comparing C against A is
# the main question. B and D separate the two changes in both directions.
PACK = [8, 4]
METHODS = {"A": (False, None), "B": (True, None), "C": (True, PACK), "D": (False, PACK)}
ORDER = "ABCDDCBA"
DEPTH = 5
PAIRS = ("AC", "AB", "DC", "AD", "BC")
WIDE_PAIRS = ("AB", "DC", "AD", "BC", "AC")
SOURCES = block.SOURCES | {"expert_run.py", "expert_check.py"}
COUNT = 40 * 256 * 2048 * (1024 + 512)
# Observed once at setup on the pinned checkpoint. No tuning input.
SIDE = {False: 255_179_008, True: 19_731_392}


GROUPED_INDEX = ev.V * (1024 + 4 * (2048 // 128) + 4) + 8192
GATE_WEIGHTS = (40 * 1280 + 10 * 1152) * 2048
QKV_WEIGHTS = 30 * 8192 * 2048


EXTRA_SHAPES = {
    "in_proj_z": (30, 4096, 2048),
    "out_proj": (30, 2048, 4096),
    "q_proj": (10, 8192, 2048),
    "o_proj": (10, 2048, 4096),
}


def has_extra(key):
    return key in ("C", "D")


def extra_size(layout, rust):
    ev.check(set(layout) == set(EXTRA_SHAPES), "Incomplete attention projections")
    size = 0
    for key, (layers, m, k) in EXTRA_SHAPES.items():
        weights = layers * m * k
        side = layout[key]["side"]
        ev.check(
            type(side) is int
            and 0 <= side <= weights
            and side % (64 if rust else 128) == 0
            and layout[key]
            == {
                "bits": 11 if rust else 12,
                "matrices": layers,
                "side": side,
                "bytes": weights * (46 if rust else 49) // 32 + side,
            },
            f"Wrong {key} layout",
        )
        size += layout[key]["bytes"]
    return size


def settings(key, wide, head_qkv=False):
    """Expert, MTP and joint head/QKV studies use a common crossover."""
    if head_qkv:
        ev.check(not wide, "Choose one study")
        return True, PACK, 7
    if wide:
        return (
            True,
            (PACK if key in ("A", "B") else [4, 4]),
            (7 if key in ("B", "C") else 5),
        )
    return *METHODS[key], DEPTH


def expert_bytes(compact):
    # Original 12 bits + 32-bit tag per 128, compact 11 bits + 32 per 64.
    return (
        COUNT * (23 if compact else 24) // 16
        + (0 if compact else COUNT // 32)
        + SIDE[compact]
    )


def draft_bytes(bits):
    size = 1_717_249_536 + 71_516_160
    if bits is not None:
        for n, b in zip((2048 * (8192 + 4096), COUNT // 40), bits, strict=True):
            size += n * b // 8 + 4 * (n // 128) - 2 * n
    return size


def footprint(compact, original):
    size = expert_bytes(compact)
    return {
        "bits": 11 if compact else 12,
        "matrices": 80,
        "experts": size,
        "side": SIDE[compact],
        "total": original - expert_bytes(False) + size,
    }


def uses_pairs(key):
    return key in ("B", "C")


def compact_footprint(original, counts):
    # Each projection pads its own two-word side entries to a whole
    # 64-byte literal row. All original literal rows are still present.
    ev.check(
        type(counts) is list
        and len(counts) == 80
        and all(
            type(c) is int and 0 <= c <= (2**22 if i % 2 == 0 else 2**21)
            for i, c in enumerate(counts)
        )
        and 2 * sum(counts) >= SIDE[True] // 64,
        "Bad paired escape counts",
    )
    side = SIDE[True] + 64 * sum((c + 7) // 8 for c in counts)
    size = COUNT * 45 // 32 + side
    return {
        "bits": 11,
        "matrices": 80,
        "experts": size,
        "side": side,
        "total": original - expert_bytes(False) + size,
    }


def has_gate_kv(key):
    return key in ("B", "C")


def head_bits(key, gate_kv=False):
    return 4 if gate_kv or key in ("B", "C") else 5


def check_gates(key, layout):
    if not has_gate_kv(key):
        ev.check(
            layout == {"tables": 0, "bytes": 0, "side": 0}, "Unexpected gate/KV tiles"
        )
        return
    side = layout["side"]
    ev.check(
        type(side) is int
        and 0 <= side <= GATE_WEIGHTS
        and side % 64 == 0
        and layout
        == {"tables": 50, "bytes": GATE_WEIGHTS * 23 // 16 + side, "side": side},
        "Wrong gate/KV layout",
    )


def rust_qkv(key):
    return key in ("C", "D")


def check_qkv(layout, rust):
    side = layout["side"]
    ev.check(
        layout["bits"] == (11 if rust else 12)
        and layout["matrices"] == 30
        and type(side) is int
        and 0 <= side <= QKV_WEIGHTS
        and side % (64 if rust else 128) == 0
        and layout["bytes"] == QKV_WEIGHTS * (46 if rust else 49) // 32 + side,
        "Wrong QKV layout",
    )


def check_vectors(run, key):
    counts = run["vectors"]
    ev.check(
        counts
        == {
            "qkv": 30 * has_extra(key),
            "extra": 80 * has_extra(key),
            "experts": 80 * uses_pairs(key),
        }
        and all(type(v) is int for v in counts.values()),
        "Wrong count of vectorized matrices",
    )


def check_run(
    run,
    i,
    control,
    plain,
    *,
    wide=False,
    native_qkv=None,
    gate_kv=False,
    native_extra=None,
    paired_experts=False,
    vectors=False,
):
    key = ORDER[i]
    head_qkv = native_qkv is not None
    compact, bits, depth = settings(key, wide, head_qkv)
    prior = settings(ORDER[i - 1], wide, head_qkv)[0] if i else False
    storage = footprint(compact, control["model_bytes"])
    index = greedy.INDEX_BYTES
    extended = native_extra is not None
    switched = prior != compact
    move = vectors and (i == 0 or has_extra(ORDER[i - 1]) != has_extra(key))
    if vectors:
        ev.check(paired_experts, "Use paired experts for the vector comparison")
        check_vectors(run, key)
    else:
        ev.check("vectors" not in run, "Unrequested vector read counts")
    if paired_experts:
        ev.check(extended and gate_kv and compact, "Missing paired expert controls")
        if vectors or uses_pairs(key):
            storage = compact_footprint(control["model_bytes"], run["pair_counts"])
        else:
            ev.check(run["pair_counts"] == [], "Unrequested paired experts")
        switched = i == 0 or uses_pairs(ORDER[i - 1]) != uses_pairs(key)
    else:
        ev.check("pair_counts" not in run, "Unexpected paired storage")
    if extended:
        ev.check(gate_kv and head_qkv, "Missing attention controls")
        active = vectors or has_extra(key)
        before = extra_size(native_extra, False)
        after = extra_size(run["extra"], active)
        storage["total"] += after - before
        changed = move if vectors else i > 0 and has_extra(ORDER[i - 1]) != active
        elapsed = run["extra_s"]
        ev.check(
            (active or run["extra"] == native_extra)
            and ev.finite(elapsed)
            and (elapsed > 0 if changed else elapsed == 0),
            "Unexpected attention conversion",
        )
    else:
        ev.check(
            "extra" not in run and "extra_s" not in run, "Unexpected attention layout"
        )
    if gate_kv:
        ev.check(head_qkv, "Missing combined QKV study")
        check_gates("C" if paired_experts else key, run["gate_kv"])
    if head_qkv:
        if head_bits(key, gate_kv) == 4:
            index = GROUPED_INDEX
        rust = extended or rust_qkv(key)
        check_qkv(native_qkv, False)
        check_qkv(run["qkv"], rust)
        storage["total"] += run["qkv"]["bytes"] - native_qkv["bytes"]
        changed = i == 0 if extended else i > 0 and rust_qkv(ORDER[i - 1]) != rust
        if vectors:
            changed = move
        elapsed = run["qkv_s"]
        ev.check(
            run["screen_bits"] == head_bits(key, gate_kv)
            and (rust or run["qkv"] == native_qkv)
            and ev.finite(elapsed)
            and (elapsed > 0 if changed else elapsed == 0),
            "Unexpected QKV switch or screening index",
        )
    ev.check(
        run["method"] == key
        and type(run["run"]) is int
        and run["run"] == i
        and run["storage"] == storage
        and run["projection_bits"] == bits
        and run["draft_bytes"] == draft_bytes(bits)
        and run["packed_layers"] == (4 if bits else 0)
        and run["index_bytes"] == index
        and run["prefill_bytes"] == (greedy.RESIDENT if wide or head_qkv else 0)
        and run.get("depth", None if wide or head_qkv else 5) == depth,
        "Unexpected projection, layout or run order",
    )
    ev.check(
        ev.finite(run["switch_s"])
        and (run["switch_s"] > 0 if switched else run["switch_s"] == 0),
        "Unexpected expert conversion",
    )
    for field in ("capture_s", "draft_s"):
        ev.check(ev.finite(run[field]) and run[field] > 0, "Invalid startup cost")
    for field in ("before", "after"):
        ev.check(
            set(run[field]) == {"temperature_c", "sm_mhz", "mem_mhz", "power_w"},
            "No telemetry",
        )
    ev.check(
        len(run["draft_us"]) == block.EVENTS
        and all(ev.finite(v) and v > 0 for v in run["draft_us"]),
        "Bad draft sample",
    )
    ev.check(
        run["traces_sha256"] == ev.fingerprint(control["traces"])
        and run["greedy_traces"]
        == {
            k: ev.fingerprint([v["output"], v["cache"]])
            for k, v in control["traces"].items()
        },
        "Full scores or cache changed",
    )
    public = run["public"]
    community.public(public)
    history.compare_public(public, plain["public"], True)
    history.proposals(public["samples"], depth, mtp_auto=True)


def paired(x, y, same_draft):
    diff = block.contrast(x, y)
    left = x["public"]["samples"]
    right = y["public"]["samples"]
    for a, b in zip(left, right, strict=True):
        ev.check(a["ids_sha256"] == b["ids_sha256"], "Changed prompt IDs")
        if same_draft:
            ev.check(
                all(
                    a[k] == b[k]
                    for k in ("checked", "drafted", "matched", "single_steps")
                ),
                "Changed proposal history with identical draft",
            )
    return diff


def analyze(
    data,
    reference,
    control,
    natural,
    plain,
    *,
    git,
    wide=False,
    head_qkv=False,
    gate_kv=False,
    attn_proj=False,
    paired_experts=False,
    vectors=False,
):
    ev.check(
        sum([wide, head_qkv, gate_kv, attn_proj, paired_experts, vectors]) <= 1,
        "Choose one panel",
    )
    paired_experts = paired_experts or vectors
    attn_proj = attn_proj or paired_experts
    gate_kv = gate_kv or attn_proj
    head_qkv = head_qkv or gate_kv
    retrieval_check.provenance(
        data, reference, SOURCES, git, builds=search_check.BUILDS
    )
    ev.check(
        data.get("study", "storage")
        == (
            "vectors"
            if vectors
            else "paired-experts"
            if paired_experts
            else "attn-proj"
            if attn_proj
            else "gate-kv"
            if gate_kv
            else "head-qkv"
            if head_qkv
            else "wide"
            if wide
            else "storage"
        )
        and data.get("audit_method", "C") == ("B" if wide else "C")
        and data["profile"] == greedy.PROFILE == plain["profile"] == control["profile"]
        and data["baseline"] == plain["verified"]
        and data["model_bytes"] == control["model_bytes"] <= data["load_peak"]
        and data["weights_native"]
        == data["weights_rust"]
        == ev.fingerprint(control["weights"])
        and control["weights"]["checked"]["experts"] == COUNT
        and len(data["runs"]) == len(ORDER),
        "Wrong baseline, source verification or run count",
    )
    block.audit_primary(data["audit"], control, natural, plain)
    groups = {key: [] for key in METHODS}
    cases = []
    native_qkv = data["qkv_native"] if head_qkv else None
    if head_qkv:
        ev.check(isinstance(native_qkv, dict), "Missing QKV control")
    native_extra = data["extra_native"] if attn_proj else None
    if attn_proj:
        ev.check(isinstance(native_extra, dict), "Missing attention control")
    for i, run in enumerate(data["runs"]):
        check_run(
            run,
            i,
            control,
            plain,
            wide=wide,
            native_qkv=native_qkv,
            gate_kv=gate_kv,
            native_extra=native_extra,
            paired_experts=paired_experts,
            vectors=vectors,
        )
        if paired_experts and (vectors or uses_pairs(run["method"])):
            ev.check(
                run["pair_counts"] == data["runs"][2]["pair_counts"],
                "Changed pair counts",
            )
        if paired_experts or (gate_kv and has_gate_kv(run["method"])):
            ev.check(
                run["gate_kv"] == data["runs"][2]["gate_kv"], "Gate/KV storage drift"
            )
        if attn_proj and (vectors or has_extra(run["method"])):
            ev.check(
                run["extra"] == data["runs"][2]["extra"], "Attention projection drift"
            )
        if head_qkv and (attn_proj or rust_qkv(run["method"])):
            ev.check(run["qkv"] == data["runs"][2]["qkv"], "QKV storage drift")
        key = run["method"]
        groups[key].append(run)
        sample = run["public"]["samples"]
        cases.append({"run": i, "method": key, **search_check.aggregate(sample)})
    result = {}
    for key, (first, second) in groups.items():
        paired(first, second, True)
        _, bits, depth = settings(key, wide, head_qkv)
        xs = first["public"]["samples"] + second["public"]["samples"]
        result[key] = {
            "expert_bytes": first["storage"]["experts"],
            "model_bytes": first["storage"]["total"],
            "draft_bytes": first["draft_bytes"],
            "draft_us": median(first["draft_us"] + second["draft_us"]),
            "median_ttft_ms": median(x["ttft_ms"] for x in xs),
            "median_decode": median(x["decode_tok_s"] for x in xs),
            **search_check.aggregate(xs),
            **history.proposals(xs, depth, mtp_auto=True),
        }
        if vectors:
            result[key].update(
                vector_experts=int(uses_pairs(key)), vector_attn=int(has_extra(key))
            )
        if paired_experts:
            result[key].update(
                paired_experts=int(vectors or uses_pairs(key)),
                overflow_pairs=sum(first["pair_counts"]),
                expert_side_bytes=first["storage"]["side"],
            )
        if attn_proj:
            result[key].update(
                projection_bits=11 if vectors or has_extra(key) else 12,
                projection_bytes=extra_size(first["extra"], vectors or has_extra(key)),
            )
        if gate_kv:
            result[key]["gate_kv_bytes"] = first["gate_kv"]["bytes"]
        if head_qkv:
            result[key].update(
                screen_bits=head_bits(key, gate_kv),
                index_bytes=first["index_bytes"],
                qkv_bits=first["qkv"]["bits"],
                qkv_bytes=first["qkv"]["bytes"],
            )
        if wide or head_qkv:
            result[key].update(
                prefill_bytes=first["prefill_bytes"],
                q_o_bits=bits[0],
                expert_bits=bits[1],
                depth=depth,
                capture_s=median((first["capture_s"], second["capture_s"])),
            )
    comparisons = {}
    for pair in WIDE_PAIRS if wide else PAIRS:
        a, b = pair
        tests = [
            paired(
                x, y, settings(a, wide, head_qkv)[1:] == settings(b, wide, head_qkv)[1:]
            )
            for x, y in zip(groups[a], groups[b], strict=True)
        ]
        ratios = {
            "decode_ratio": result[b]["decode_tok_s"] / result[a]["decode_tok_s"],
            "wall_ratio": result[b]["e2e_tok_s"] / result[a]["e2e_tok_s"],
            "wins_decode": sum(t["wins_decode"] for t in tests),
            "wins_wall": sum(t["wins_wall"] for t in tests),
            "sets": tests,
        }
        comparisons[pair] = ratios
    return {"runs": cases, "summary": result, "comparisons": comparisons}


def table(
    summary,
    *,
    wide=False,
    head_qkv=False,
    gate_kv=False,
    attn_proj=False,
    paired_experts=False,
    vectors=False,
):
    paired_experts = paired_experts or vectors
    attn_proj = attn_proj or paired_experts
    gate_kv = gate_kv or attn_proj
    head_qkv = head_qkv or gate_kv
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    fields = [
        "expert_bytes",
        "model_bytes",
        "draft_bytes",
        "draft_us",
        "blocks",
        "accepted",
        "proposals",
        "verified_proposals",
        "median_ttft_ms",
        "median_decode",
        "decode_tok_s",
        "e2e_tok_s",
    ]
    if head_qkv:
        fields[:0] = ["screen_bits", "index_bytes", "qkv_bits", "qkv_bytes"]
    if wide or head_qkv:
        fields[:0] = ["depth", "q_o_bits", "expert_bits", "prefill_bytes", "capture_s"]
    if gate_kv:
        fields[:0] = ["gate_kv_bytes"]
    if attn_proj:
        fields[:0] = ["projection_bits", "projection_bytes"]
    if paired_experts:
        fields[:0] = ["paired_experts", "overflow_pairs", "expert_side_bytes"]
    if vectors:
        fields[:0] = ["vector_experts", "vector_attn"]
    writer.writerow(["method", "rust_experts", "packed_mtp", *fields])
    for key in METHODS:
        expert, bits, _ = settings(key, wide, head_qkv)
        row = summary["summary"][key]
        writer.writerow(
            [
                key,
                int(expert),
                int(bits is not None),
                *[round(row[f], 5) for f in fields],
            ]
        )
    return buf.getvalue()


def main(a):
    if a.folder is None:
        a.folder = (
            OUT.with_name("vectors")
            if a.vectors
            else OUT.with_name("paired-experts")
            if a.paired_experts
            else OUT.with_name("attn-proj")
            if a.attn_proj
            else OUT.with_name("gate-kv")
            if a.gate_kv
            else OUT.with_name("head-qkv")
            if a.head_qkv
            else OUT.with_name("wide")
            if a.wide
            else OUT
        )
    inputs = greedy.controls(a.records, a.prior, git=a.git)
    summary = analyze(
        ev.read(a.folder / "experts.json"),
        *inputs,
        git=a.git,
        wide=a.wide,
        head_qkv=a.head_qkv,
        gate_kv=a.gate_kv,
        attn_proj=a.attn_proj,
        paired_experts=a.paired_experts,
        vectors=a.vectors,
    )
    for name, text in (
        ("summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"),
        (
            "summary.csv",
            table(
                summary,
                wide=a.wide,
                head_qkv=a.head_qkv,
                gate_kv=a.gate_kv,
                attn_proj=a.attn_proj,
                paired_experts=a.paired_experts,
                vectors=a.vectors,
            ),
        ),
    ):
        path = a.folder / name
        if a.write:
            path.write_text(text)
        ev.check(path.read_text() == text, "Rebuild " + name)
    print(
        table(
            summary,
            wide=a.wide,
            head_qkv=a.head_qkv,
            gate_kv=a.gate_kv,
            attn_proj=a.attn_proj,
            paired_experts=a.paired_experts,
            vectors=a.vectors,
        ),
        end="",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--vectors", action="store_true", help="Check the vector reads crossover"
    )
    group.add_argument(
        "--paired-experts",
        action="store_true",
        help="Check the paired expert and attention crossover",
    )
    group.add_argument(
        "--attn-proj", action="store_true", help="Check all Rust attention projections"
    )
    group.add_argument(
        "--gate-kv",
        action="store_true",
        help="Check Rust gate and attention K/V projections",
    )
    group.add_argument(
        "--head-qkv", action="store_true", help="Check grouped screening and Rust QKV"
    )
    group.add_argument(
        "--wide",
        action="store_true",
        help="Check the MTP depth and Q/O precision panel",
    )
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--prior", type=Path, default=ev.OUT.parent / "accelerated")
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args())
