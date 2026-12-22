"""Audit a 2x2x2x2 replacement study of the two gates on native Qwen4 activations."""

import argparse
import json
from pathlib import Path

import evidence as ev
import final_summary
import fla_check
import fla_package
import retrieval_check
import search_check

SOURCES = fla_check.SOURCES | {"fla_factors.py", "fla_factors_check.py"}
FACTORS = ("norm_cast", "weight_cast", "reference_rstd", "reference_sigmoid")


def factorial(v, rstd, ref_std, w, tri_gate, ref_gate):
    # Flags select individual reference operations. Keep the arithmetic in
    # the same order for every arm and apply one final BF16 conversion.
    for i in range(16):
        norm = v * (ref_std if i & 4 else rstd)[:, None]
        if i & 1:
            norm = norm.bfloat16().float()
        weighted = norm * w
        if i & 2:
            weighted = weighted.bfloat16().float()
        yield (weighted * (ref_gate if i & 8 else tri_gate)).bfloat16()


def validate_row(values, limit):
    fla_check.counts(values, 35, limit)
    actual, normalizer, gate = values[:3]
    ev.check(normalizer <= limit // 128, "Too many changed rows")
    for i in range(16):
        t, f = values[3 + 2 * i : 5 + 2 * i]
        ev.check(abs(t - f) <= actual <= t + f, "Inconsistent Hamming distances")
        # Without a change in the corresponding factor the output cannot
        # move. The RMS multiplier is shared by all 128 values in a row.
        for mask, extent in ((4, 128 * normalizer), (8, gate)):
            for j in range(2):
                ev.check(
                    abs(values[3 + 2 * i + j] - values[3 + 2 * (i ^ mask) + j])
                    <= extent,
                    "Exceeded changed factor support",
                )
    ev.check(values[4] == values[33] == 0, "Did not reproduce both endpoints")


def totals(item, key, ref, prior):
    length = ev.CASES[key][0]
    steps, layers = item["by_step"], item["by_layer"]
    ev.check(
        item["trace"] == ev.fingerprint(ref)
        and len(steps) == 128
        and len(layers) == 30,
        "Incomplete replay",
    )
    for i, row in enumerate(steps):
        validate_row(row, (length if not i else 1) * 4096 * 30)
    for row in layers:
        validate_row(row, (length + 127) * 4096)
    ev.check(
        [row[0] for row in steps] == prior["changed_by_step"]
        and [row[0] for row in layers] == prior["changed_by_layer"],
        "Different FLA baseline",
    )
    total = list(map(sum, zip(*layers, strict=True)))
    ev.check(
        total == list(map(sum, zip(*steps, strict=True))), "Layer/step counts differ"
    )
    for i, k in enumerate(("late", "norm_only", "weight_only", "staged")):
        ev.check(total[27 + i * 2] == prior["totals"][k], "Different BF16 rounding arm")
    ev.check(total[28] == prior["totals"]["late_vs_fla"], "Different late/FLA distance")
    return {
        "elements": 30 * (length + 127) * 4096,
        "fla_vs_torch": total[0],
        "rstd_rows": total[1],
        "sigmoid_values": total[2],
        "cases": [
            {
                "mask": i,
                "reference": [
                    name for pos, name in enumerate(FACTORS) if i & (1 << pos)
                ],
                "vs_torch": total[3 + 2 * i],
                "vs_fla": total[4 + 2 * i],
            }
            for i in range(16)
        ],
    }


def audit(data, trace, ref, *, git):
    retrieval_check.provenance(data, ref, SOURCES, git, builds=search_check.BUILDS)
    fla_check.audit_trace(trace, ref, git=git)
    ev.check(
        data["pin"] == fla_package.PINS
        and data["control"] == trace["verified"]
        and data["cases"].keys() == ev.CASES.keys(),
        "Wrong factor sweep",
    )
    return {
        k: totals(rec, k, ref["traces"][k], trace["cases"][k])
        for k, rec in data["cases"].items()
    }


def report(a):
    ref, _ = fla_check.prior(a.records, a.panel, a.git)
    result = audit(
        ev.read(a.folder / "factors.json"),
        ev.read(a.folder / "trace.json"),
        ref,
        git=a.git,
    )
    raw = (
        json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()
    dest = a.folder / "factor-summary.json"
    if a.write:
        dest.write_bytes(raw)
    ev.check(dest.read_bytes() == raw, "Stale factors")
    for k, rec in result.items():
        print(k, [item["vs_torch"] for item in rec["cases"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=fla_check.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--panel", type=Path, default=final_summary.DEST)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
