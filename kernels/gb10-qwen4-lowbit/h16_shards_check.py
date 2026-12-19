"""Audit isolated and canonical W3 + H16 conversions against the entire checkpoint."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cyclic_check as cyclic
import evidence as ev
import retrieval_check

SOURCES = cyclic.SOURCES | {"h16_shards_run.py", "h16_shards_check.py", "study.py"}
ARCHIVE = "cc329fd7026c19983abed66e82c0181d2132ed5441c5c91e3f32b8499bfeccd5"
OUT = ev.OUT.parent / "h16-shards"
SAMPLE = ev.OUT.parent / "parity" / "sample.json"
CONTROL = ev.OUT.parent / "parity-model"
EMPTY = hashlib.sha256(b"").hexdigest()


def limits(m, k):
    n = m * k
    return {
        "code": 3 * n // 128,
        "tag": 0,
        "base.low": n // 8,
        "base.high": n // 16,
        "base.scale": n // 128,
        "base.column": k,
        "base.bias": 2048,
        "base": n,
        "decoded": n,
    }


def checked(row, old, m, k):
    ev.check(row["input_sha256"] == old["input_sha256"], "Changed BF16 expert source")
    prior = row["prior"]
    ev.check(prior[0] == old["prior"], "Changed single-expert prior")
    ev.sha(prior[1])
    ev.check(
        type(prior[2]) is int
        and 0 <= prior[2] <= k
        and (prior[2] == 0) == (prior[0] == prior[1]),
        "Wrong prior count",
    )
    sizes = limits(m, k)
    shard = row["shard"]
    history = row["old_vs_cache"]
    independent = old["methods"]["h16"]
    ev.check(
        row["bytes"]
        == independent["bytes"]
        == m * k * 3 // 8 + m * k // 128 * 14 + 2 * k + 4096,
        "Wrong byte count",
    )
    spec = {
        "code": independent["code"],
        "tag": EMPTY,
        "base": old["methods"]["base"]["decoded"],
        "decoded": independent["decoded"],
        **dict(
            zip(
                ("base.scale", "base.column", "base.bias"),
                old["stable_sha256"],
                strict=True,
            )
        ),
    }
    ev.check(
        set(history) == set(sizes) and set(shard) == set(sizes) - {"base"},
        "Incomplete parameter audit",
    )
    counts = {}
    for key, n in sizes.items():
        a, b, num = history[key]
        ev.sha(a)
        ev.sha(b)
        ev.check(
            type(num) is int and 0 <= num <= n and (a == b) == (num == 0),
            "Hash and mismatch count disagree",
        )
        if key in spec:
            ev.check(
                a == spec[key], "Could not reproduce the original standalone conversion"
            )
        if key != "base":
            ev.check(shard[key] == b, "Shard mismatch in " + key)
        counts[key] = num
    ev.check(
        counts["tag"] == counts["base.bias"] == 0, "Changed pair dictionary or tag"
    )
    cause = "same"
    if any(counts.values()):
        alt = row["column_substitution"]
        ev.check(
            set(alt) == set(sizes)
            and all(type(alt[k]) is int and 0 <= alt[k] <= n for k, n in sizes.items()),
            "Invalid substitution",
        )
        distance = row["max_half_steps"]
        ev.check(
            type(distance) is int
            and 0 <= distance <= 65535
            and (distance > 0) == (counts["base.column"] > 0),
            "Wrong FP16 gap",
        )
        ev.check(alt["base.column"] == 0, "Column substitution did not take")
        if counts["base.column"] == 0:
            ev.check(
                alt == counts, "Substitution of identical columns changed conversion"
            )
        cause = "column" if not any(alt.values()) else "other"
    else:
        ev.check(
            "column_substitution" not in row and "max_half_steps" not in row,
            "Unnecessary substitution",
        )
    return {
        "layer": row["layer"],
        "expert": row["expert"],
        "part": row["part"],
        "elements": m * k,
        "prior": prior[2],
        **counts,
        "max_half_steps": row.get("max_half_steps", 0),
        "after_column": row.get("column_substitution", {}).get("decoded", 0),
        "effect": cause,
        "shard_differences": 0,
    }


def audit(data, sample, control, *, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        control["profile"] == "parity-h16"
        and set(control["verified"]) == {"traces", "quality", "wiki"}
        and data["cache"] == control["cache"]["sha256"],
        "Changed full-model checkpoint",
    )
    ev.sha(data["cache"])
    ev.check(
        data["sample"]
        == sample["verified"]
        == ARCHIVE
        == ev.fingerprint({k: v for k, v in sample.items() if k != "verified"}),
        "Changed independent record",
    )
    isolated = [r for r in sample["rows"] if r["bits"] == 3]
    ev.check(
        len(data["rows"]) == len(isolated) == 80, "Expected two projections per layer"
    )
    out = io.StringIO()
    writer = None
    for i, (row, prior) in enumerate(zip(data["rows"], isolated, strict=True)):
        part, m, k = cyclic.PARTS[i % 2]
        want = (i // 2, cyclic.index(i // 2), part)
        for v in (row, prior):
            ev.check((v["layer"], v["expert"], v["part"]) == want, "Changed expert")
        item = checked(row, prior, m, k)
        if writer is None:
            writer = csv.DictWriter(out, fieldnames=list(item), lineterminator="\n")
            writer.writeheader()
        writer.writerow(item)
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--sample", type=Path, default=SAMPLE)
    p.add_argument("--control", type=Path, default=CONTROL)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = audit(
        ev.read(a.folder / "shards.json"),
        ev.read(a.sample),
        ev.read(a.control / "parity-h16.json"),
        git=a.git,
    )
    key = a.folder / "summary.csv"
    if a.write:
        key.write_text(report)
    ev.check(key.read_bytes() == report.encode(), "Stale shard report")
    print(report, end="")
