"""Estimate W3 expert payload per step from actual GB10 routing decisions.

The byte model charges each active expert's codes and FP16 block scales
once per layer. It is independent of observed DRAM transactions.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import column_tiles_check as column
import decode_windows_check as windows
import evidence as ev

OUT = windows.OUT.parent / "route-pressure"
SLOTS = 32
PER = 8
LAYERS = 40
STEPS = 511
# 3-bit codes and one FP16 scale per 128 weights.
BYTES = (1024 * 2048 + 2048 * 512) * (3 * 128 // 8 + 2) // 128
RATE = 273  # GB/s in decimal units


def jobs(row):
    if any(len(set(row[p : p + PER])) != PER for p in range(0, len(row), PER)):
        raise ValueError("Duplicate expert in a request")
    return Counter(row)


def bundles(data, width):
    """Group the known trace into consecutive windows with at most 32 lanes per job."""
    stride = SLOTS * PER
    units = []
    unique = overflow = 0
    for i in range(0, STEPS, width):
        n = min(width, STEPS - i)
        hist = Counter()
        for layer in range(LAYERS):
            # Aggregate only within the same layer and the current time group.
            off = (i * LAYERS + layer) * stride
            delta = LAYERS * stride
            row = b"".join(
                data[pos : pos + stride] for pos in range(off, off + n * delta, delta)
            )
            counts = jobs(row)
            hist.update(counts.values())
            unique += len(counts)
        current = sum(c * ((k + 31) // 32) for k, c in hist.items())
        overflow += sum(c * ((k - 1) // 32) for k, c in hist.items())
        ev.check(
            sum(c * k for k, c in hist.items()) == n * LAYERS * stride, "Lost routes"
        )
        units.append(current)
    ev.check(unique + overflow == sum(units), "Group accounting")
    return {
        "groups": len(units),
        "jobs": sum(units),
        "overflow": overflow,
        "last": units[-1],
        "payload_bytes": sum(units) * BYTES,
    }


def per_step(data, masks):
    stride = SLOTS * PER
    n = STEPS * LAYERS
    ev.check(len(data) == n * stride, "Truncated routing data")
    ev.check(masks == b"\xff" * (n * 4), "Not all 32 requests are live")
    table = []
    for i in range(STEPS):
        row = Counter()
        for layer in range(LAYERS):
            off = (i * LAYERS + layer) * stride
            counts = jobs(data[off : off + stride])
            row.update(counts.values())
            row[0] += 256 - len(counts)
        table.append([row[k] for k in range(SLOTS + 1)])
    return {"sha256": hashlib.sha256(data).hexdigest(), "live": n, "histograms": table}


def payload(total, slots, elapsed):
    ev.check(type(elapsed) is int and elapsed > 0, "Missing CUDA timing")
    b = total * BYTES
    return {
        "steps": slots,
        "jobs": total,
        "projection_ns": elapsed,
        "bytes": b,
        "model_ms_per_step": b / (RATE * slots * 1e6),
        "effective_gb_s": b / elapsed,
    }


def compare(proof, result):
    ev.check(
        set(proof) == set(result) - {"verified"} and list(proof["arms"]) == ["both"],
        "Wrong replay",
    )
    ev.check(
        all(proof[k] == result[k] for k in proof if k not in ("arms", "peak")),
        "Replay provenance changed",
    )
    arm = proof["arms"]["both"]
    known = result["arms"]["both"]
    ev.check(
        set(arm) == set(known) - {"windows", "instrumented"}
        and all(arm[k] == known[k] for k in arm if k != "setup_ns")
        and windows.w.positive(arm["setup_ns"])
        and windows.w.positive(proof["peak"]),
        "Different outputs or graph",
    )


def predict(history, limit, minimum):
    """Most recent occurrence of the longest suffix with a known continuation."""
    size = len(history)
    for k in range(min(16, size - 1), minimum - 1, -1):
        # Find a previous occurrence ending strictly before this prefix ends.
        off = history.rfind(history[-k:], 0, size - 1)
        if off >= 0:
            return history[off + k : off + k + limit]
    return ""


def pattern(row):
    ev.check(len(row) == STEPS + 1, "Truncated output")
    symbols = set()
    for k in row:
        ev.check(type(k) is int and 0 <= k <= len(symbols), "Noncanonical token order")
        symbols.add(k)
    # One Python character per canonical symbol, with no UTF-8 conversion.
    return "".join(map(chr, row))


def timeline(seq, width, minimum):
    t = 0
    while t < STEPS:
        guess = predict(seq[: t + 1], min(width - 1, STEPS - t - 1), minimum)
        matched = 0
        for z in guess:
            if seq[t + 1 + matched] != z:
                break
            matched += 1
        # The target always advances once, including after a rejected proposal.
        yield (t, matched + 1, len(guess) + 1)
        t += matched + 1


def simulate(data, patterns, width, minimum):
    """Counterfactual. Rejected continuations have unknown routes."""
    ev.check(len(patterns) == SLOTS, "Wrong token stream count")
    steps = [list(timeline(pattern(row), width, minimum)) for row in patterns]
    rounds = max(map(len, steps))
    work = committed = accepted = proposed = cost = 0
    for t in range(rounds):
        offsets = []
        for slot, trace in enumerate(steps):
            if t >= len(trace):
                continue
            start, take, issued = trace[t]
            offsets.extend(
                (s * LAYERS * SLOTS + slot) * PER for s in range(start, start + take)
            )
            work += issued
            committed += take
            proposed += issued - 1
            accepted += take - 1
        for layer in range(LAYERS):
            offset = layer * SLOTS * PER
            row = b"".join(data[p + offset : p + offset + PER] for p in offsets)
            cost += sum((v + SLOTS - 1) // SLOTS for v in Counter(row).values())
    ev.check(
        committed == SLOTS * STEPS and work - committed == proposed - accepted,
        "Lost token",
    )
    # Each rejected input visits PER experts per layer. In the worst
    # accounting case every such visit requires another 32-position job.
    return {
        "rounds": rounds,
        "proposed": proposed,
        "accepted": accepted,
        "positions": work,
        "matched_jobs": cost,
        "max_jobs": cost + (work - committed) * PER * LAYERS,
    }


def audit(data, masks, proof, result, observed, patterns):
    compare(proof, result)
    routes = per_step(data, masks)
    stats = column.distribution(routes)
    ev.check(observed == routes, "Archived W3 choices differ")
    timing = {}
    for window in result["arms"]["both"]["windows"]:
        start = str(window["start"])
        group = stats[start]
        n = window["count"]
        ev.check(group["count"] == n == 8, "Wrong timing interval")
        total = sum(group["histogram"][1:])
        elapsed = sum(
            window["by_name"]["w3_vector_tiles_" + tag][1] for tag in ("up", "down")
        )
        timing[start] = payload(total, n, elapsed)
    totals = {str(w): bundles(data, w) for w in (1, 2, 4, 8)}
    ev.check(
        totals["1"]["payload_bytes"] == stats["0"]["unique_weight_bytes"],
        "Unexpected payload",
    )
    return {
        "sha256": routes["sha256"],
        "bytes_per_job": BYTES,
        "start_jobs": sum(routes["histograms"][0][1:]),
        "end_jobs": sum(routes["histograms"][-1][1:]),
        "windows": timing,
        "ideal": totals,
        "suffix": {
            f"{width}/{minimum}": simulate(data, patterns, width, minimum)
            for width, minimum in ((2, 1), (2, 3), (4, 3), (8, 3))
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    windows.ab.options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--decode", type=Path, default=windows.OUT)
    p.add_argument("--column", type=Path, default=column.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    root = a.folder
    result = ev.read(a.decode / "result.json")
    windows.audit(result, windows.ab.inputs(a), a.git)
    observed = ev.read(a.column / "result.json")["routes"]
    out = audit(
        (root / "routes.bin").read_bytes(),
        (root / "masks.bin").read_bytes(),
        ev.read(root / "proof.json"),
        result,
        observed,
        ev.read(root / "patterns.json"),
    )
    path = root / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2) + "\n")
    ev.check(out == ev.read(path), "Changed route estimate")
    print(out)


if __name__ == "__main__":
    main()
