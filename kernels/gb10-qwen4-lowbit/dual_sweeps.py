"""Keep adjacent six-prompt sweeps together in the INT8 paired comparison."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import dual_attention_check as base
import evidence as ev


def rates(items):
    total = sum(r["total_ms"] for r in items)
    first = sum(r["ttft_ms"] for r in items)
    decode = sum(127000 / r["decode_tok_s"] for r in items)
    return (
        len(items) * 128000 / total,
        len(items) * 127000 / decode,
        first / len(items),
    )


def check(src):
    # Computing an average of six throughputs would upweight shorter requests.
    runs = src["trials"]
    ev.check(
        tuple(x["mode"] for x in runs) == tuple(map(base.arm, base.ORDER)),
        "Changed trial order",
    )
    rows = []
    all_by_arm = {k: [] for k in base.ARMS}
    for u, v in zip(runs[::2], runs[1::2], strict=True):
        pair = {x["mode"]: x["timed"] for x in (u, v)}
        a, b = base.ARMS
        for k in base.ARMS:
            ev.check(
                [r["case"] for r in pair[k]] == list(base.common.CASES),
                "Changed prompts",
            )
            all_by_arm[k].extend(pair[k])
        rates_a, rates_b = rates(pair[a]), rates(pair[b])
        rows.append(
            [100 * (x / y - 1) for x, y in zip(rates_b[:2], rates_a[:2], strict=True)]
        )
    summary = base.speed([run["timed"] for run in runs])
    for k in base.ARMS:
        orig = summary["rates"][k]
        for label, observed in zip(
            ("all_tok_s", "decode_tok_s", "first_ms"), rates(all_by_arm[k]), strict=True
        ):
            ev.check(abs(observed - orig[label]) < 1e-6, "Reconstructed time mismatch")
    return tuple(tuple(row) for row in rows)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", nargs="?", default=base.OUT, type=Path)
    args.add_argument("--write", action="store_true")
    a = args.parse_args()
    result = {}
    for profile in base.PROFILES:
        src = ev.read(a.folder / (profile + ".json"))
        pairs = check(src)
        record = result[profile] = {"pairs": pairs, "source": ev.fingerprint(src)}
        print(
            profile,
            "whole / decode (percent)",
            [(round(a, 3), round(b, 3)) for a, b in pairs],
        )
        for sign in (True, False):
            kind = "AB" if sign else "BA"
            side = [
                value
                for value, (u, v) in zip(
                    pairs,
                    zip(base.ORDER[::2], base.ORDER[1::2], strict=True),
                    strict=True,
                )
                if (u + v) == kind
            ]
            ev.check(len(side) == 4, "Unbalanced order")
            record[kind] = tuple(fmean(group) for group in zip(*side, strict=True))
            print(kind, tuple(round(x, 3) for x in record[kind]))
    raw = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    path = a.folder / "sweeps.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Mismatched comparisons")


if __name__ == "__main__":
    main()
