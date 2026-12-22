"""Verify the fixed public text windows and separate aggregate and per-slot rates."""

import argparse
import csv
import io
from pathlib import Path
from statistics import mean, median, stdev

import batch_check as batch
import book_inputs as book
import evidence as ev
import grid_check as grid

OUT = ev.OUT.parent / "book"
PROFILES = ("lossless-plus", "compact-fast", "channel-4")
SOURCES = batch.SOURCES | {
    "book_run.py",
    "book_inputs.py",
    "book_check.py",
    "accelerated.py",
    "accelerated_summary.py",
    "batch_check.py",
    "grid_check.py",
    "greedy_check.py",
}


def prompts(data):
    ev.check(ev.fingerprint(data["prompts"]) == book.EXPECTED, "Changed book inputs")
    return data["prompts"][book.WIDTH :]


def reference(data, base, git):
    qs = [{"ids_sha256": q["input"], "prompt_tokens": q["n"]} for q in prompts(data)]
    return batch.audit_native(data, base, qs, git, sources=SOURCES, count=book.TG)


def check_ids(shot, j, size, controls):
    ev.check(
        shot["first"] == j
        and type(shot["first"]) is int
        and shot["tokens"] == [d["output_sha256"] for d in controls[j : j + size]],
        "Changed generated IDs",
    )


def series(name, shots, control):
    size = book.WIDTH if name == "ten" else 1
    ev.check(len(shots) == book.SAMPLES // size, "Missing group")
    counts = [d["prompt"] for d in control]
    ev.check(len(counts) == book.SAMPLES, "Missing reference")
    rates = []
    first = elapsed = decode = 0
    for i, x in enumerate(shots):
        check_ids(x, i * size, size, control)
        a, b, c = x["ttft"], x["decode"], x["total"]
        ev.check(
            all(type(v) is int and v > 0 for v in (a, b, c)) and a + b <= c,
            "Invalid duration",
        )
        ev.check(
            (x["steps"] is None) == (name != "mtp"), "Unexpected proposal accounting"
        )
        first += a
        decode += b
        elapsed += c
        rates.append(size * (book.TG - 1) * 1e9 / b)
    if name == "mtp":
        grid.counts(
            [dict(s["steps"], output_tokens=book.TG) for s in shots], "rust-mtauto"
        )
    speed = 1e9 * book.SAMPLES * (book.TG - 1) / decode
    return {
        "engine": name,
        "width": size,
        "groups": len(shots),
        "first_ms": round(median(x["ttft"] for x in shots) / 1e6, 4),
        "input_tok_s": round(sum(counts) * 1e9 / first, 4),
        "decode_mean": round(mean(rates), 4),
        "decode_sd": round(stdev(rates), 4),
        "decode_tok_s": round(speed, 4),
        "per_slot_tok_s": round(speed / size, 4),
        "total_tok_s": round(1e9 * book.SAMPLES * book.TG / elapsed, 4),
    }


def validate(data, control, previous, git):
    batch.header(data, previous, git, sources=SOURCES)
    profile = data["profile"]
    ev.check(profile == previous["profile"] and profile in PROFILES, "Model mismatch")
    exact = profile == "lossless-plus"
    ev.check(
        control["profile"] == ("reference" if exact else profile)
        and data["method"] == ("resident-rust-mtauto" if exact else "rust-mtauto")
        and data["weights"] == previous["weights"]
        and data["build"] == control["build"]
        and data["sources"] == control["sources"]
        and data["full"] == ev.fingerprint(control["fixed"])
        and data["control"] == control["verified"],
        "Different release, control or state",
    )
    grid.deployment(data)
    prompts(data)
    ev.check(
        len(data["peak_bytes"]) == 2
        and all(type(x) is int and x > 0 for x in data["peak_bytes"]),
        "Invalid GPU peak",
    )
    modes = data["modes"]
    ev.check(set(modes) == {"single", "ten", "mtp"}, "Missing engine")
    return [
        {"profile": profile, **series(name, modes[name], control["fixed"])}
        for name in ("single", "mtp", "ten")
    ]


def summary(folder, records, git):
    table = []
    stock = ev.read(records / "reference.json")
    for profile in PROFILES:
        base = ev.read(records / (profile + ".json"))
        ev.validate(base, stock)
        root = folder / profile
        control = ev.read(root / "control.json")
        reference(control, stock if profile == "lossless-plus" else base, git)
        results = ev.read(root / "candidate.json")
        table.extend(validate(results, control, base, git))
    text = io.StringIO()
    out = csv.DictWriter(text, fieldnames=list(table[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(table)
    return text.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    report = summary(args.folder, args.records, args.git)
    dst = args.folder / "summary.csv"
    if args.write:
        dst.write_text(report)
    ev.check(dst.read_text() == report, "Stale results")
    print(report, end="")
