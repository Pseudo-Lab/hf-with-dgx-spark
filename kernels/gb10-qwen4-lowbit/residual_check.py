"""Offline checks for the fixed 40-layer cyclic weight samples and stream times."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import median

import cyclic_check as cyclic
import evidence as ev
import retrieval_check

OUT = ev.OUT.parent / "residual"
PRIOR = ev.OUT.parent / "ring-pairs" / "sample.json"
ARCHIVE = "ae719d5a32fa3f36755d517ff6a089eb862b8196e3cff8ce10ed13ac5a2d9f88"
SOURCES = cyclic.SOURCES | {"residual_run.py", "residual_check.py", "study.py"}
CANDIDATES = (
    ("sign", 1, False, False),
    ("walsh", 16, False, False),
    ("full", 16, False, True),
    ("walsh24", 16, True, False),
    ("trim", 16, True, True),
)
NAMES = ("base", "direct", *(c[0] for c in CANDIDATES))
PAIRS = (
    ("base", "sign"),
    ("sign", "walsh"),
    ("walsh", "full"),
    ("base", "walsh24"),
    ("walsh24", "trim"),
    ("direct", "full"),
    ("direct", "trim"),
)
SOURCES_BY_PATH = {
    "base": "base",
    "direct": "direct",
    "triton": "full",
    "rust": "full",
    "triton24": "trim",
    "rust24": "trim",
}
METHODS = tuple(SOURCES_BY_PATH)
ORDER = tuple(p for i in range(len(METHODS)) for p in METHODS[i:] + METHODS[:i])
ORDER += ORDER[::-1]
# Per-layout geometry fixed on a development sample before collecting times.
TRITON = {
    ("gate_up", 2, False): (4, 256, 4),
    ("gate_up", 3, False): (8, 256, 4),
    ("down", 2, False): (4, 256, 4),
    ("down", 3, False): (8, 256, 8),
    ("gate_up", 2, True): (4, 128, 1),
    ("gate_up", 3, True): (4, 256, 4),
    ("down", 2, True): (4, 128, 1),
    ("down", 3, True): (8, 256, 4),
}


def sizes(bits, m, k):
    n = m * k
    base = n * bits // 8 + n // 64 + k * 2 + (64 << (2 * bits))
    direct = n * (bits + 1) // 8 + n // 32 + k * 2 + (4096 if bits == 2 else 0)
    return {
        "base": base,
        "direct": direct,
        **{
            name: base + n // 128 * (13 if trim else 18)
            for name, _, trim, _ in CANDIDATES
        },
    }


def count(x):
    return type(x) is int and x >= 0


def sample(row, frozen, m, k):
    for key in (
        "layer",
        "expert",
        "bits",
        "values",
        "part",
        "input_sha256",
        "energy",
        "weighted_energy",
    ):
        ev.check(
            type(row[key]) is type(frozen[key]) and row[key] == frozen[key],
            "Wrong archived sample or baseline " + key,
        )
    ev.check(
        row["values"] == m * k and row["expert"] == cyclic.index(row["layer"]),
        "Unexpected expert or shape",
    )
    ev.sha(row["prior"])
    values = row["methods"]
    ev.check(set(values) == set(NAMES), "Missing method")
    base = values["base"]
    ev.check(
        base["bytes"] == frozen["bytes"]
        and row["stable_sha256"] == frozen["stable_sha256"][-1]
        and base["decoded"] == frozen["decoded_sha256"][-1]
        and all(base[k] == frozen[k][-1] for k in ("sse", "weighted_sse")),
        "Changed cyclic decoder or error objective",
    )
    required = sizes(row["bits"], m, k)
    groups = m * k // 128
    for name, stats in values.items():
        ev.check(
            count(stats["bytes"])
            and stats["bytes"] == required[name]
            and all(
                ev.finite(stats[key]) and stats[key] > 0
                for key in ("sse", "weighted_sse")
            ),
            "Unexpected storage or reconstruction error",
        )
        ev.sha(stats["decoded"])
        if name in ("base", "direct"):
            continue
        counts = stats["mode_counts"]
        ev.check(
            len(counts) == 16
            and all(map(count, counts))
            and sum(counts) == groups
            and count(stats["disabled"])
            and stats["disabled"] <= counts[0]
            and (counts[0] == groups if name == "sign" else counts[0] < groups)
            and stats["rust"] == stats["decoded"],
            "Unexpected basis histogram or Rust output",
        )
        for key in ("code", "tag"):
            ev.sha(stats[key])
    ev.check(set(row["eager"]) == set(METHODS), "Missing eager path")
    for path, name in SOURCES_BY_PATH.items():
        ev.check(row["eager"][path] == values[name]["decoded"], "Wrong eager decoder")
    ev.check(
        set(row["panels"]) == {f"{a}-{b}" for a, b in PAIRS}, "Missing panel comparison"
    )
    for a, b in PAIRS:
        wins, ties, losses = row["panels"][f"{a}-{b}"]
        x = values[a]["weighted_sse"]
        y = values[b]["weighted_sse"]
        ev.check(
            all(map(count, (wins, ties, losses)))
            and wins + ties + losses == groups
            and (a == "direct" or losses == 0)
            and (wins or x <= y)
            and (losses or x >= y)
            and (a != "base" or ties == values[b]["disabled"]),
            "Panel regression, wrong count or reversed comparison",
        )


def validate_stream(stream, part, bits, rows):
    name, m, k = part
    layout = {
        method: list(TRITON[name, bits, trim])
        for method, trim in (("triton", False), ("triton24", True))
    }
    ev.check(
        stream["part"] == name
        and stream["bits"] == bits
        and type(stream["bits"]) is int
        and stream["tiles"] == layout
        and all(type(v) is int for x in stream["tiles"].values() for v in x),
        "Wrong stream or launch",
    )
    matching = [r for r in rows if r["part"] == name and r["bits"] == bits]
    ev.check([r["layer"] for r in matching] == list(range(40)), "Incomplete stream")
    gold = {key: [r["eager"][key] for r in matching] for key in METHODS}
    ev.check(stream["initial"] == gold == stream["final"], "Changed graph output")
    records = stream["us"]
    ev.check(
        tuple(key for key, t in records) == ORDER
        and all(ev.finite(t) and t > 0 for _, t in records),
        "Missing or reordered graph timing pairs",
    )
    times = {key: [t for method, t in records if key == method] for key in METHODS}
    durations = {key: median(values) for key, values in times.items()}
    out = []
    for variant, a, b in [("full", "triton", "rust"), ("trim", "triton24", "rust24")]:
        ratios = [x / y for x, y in zip(times[a], times[b], strict=True)]
        out.append(
            {
                "part": name,
                "bits": bits,
                "format": variant,
                "values": m * k,
                "base_us": durations["base"],
                "direct_us": durations["direct"],
                "triton_us": durations[a],
                "rust_us": durations[b],
                "median_ratio": median(ratios),
                "wins": sum(x > 1 for x in ratios),
                "pairs": len(ratios),
            }
        )
    return out


def grouped(rows):
    for bits in (2, 3):
        for part in ("gate_up", "down", "all"):
            take = [r for r in rows if r["bits"] == bits and part in (r["part"], "all")]
            n = sum(r["values"] for r in take)
            for method in NAMES:
                comps = [r["methods"][method] for r in take]
                total = sum(a["bytes"] for a in comps)
                item = {
                    "bits": bits,
                    "part": part,
                    "format": method,
                    "matrices": len(take),
                    "values": n,
                    "bytes": total,
                    "bpw": 8 * total / n,
                }
                for prefix in ("weighted_", ""):
                    key = prefix + "sse"
                    energy = math.fsum(r[prefix + "energy"] for r in take)
                    direct = [r["methods"]["direct"][key] for r in take]
                    errs = [o[key] for o in comps]
                    item[prefix + "relative"] = math.fsum(errs) / energy
                    item[prefix + "vs_direct"] = math.fsum(errs) / math.fsum(direct)
                    item[prefix + "wins"] = sum(
                        x < y for x, y in zip(errs, direct, strict=True)
                    )
                item["rotated_panels"] = sum(
                    sum(x.get("mode_counts", [])[1:]) for x in comps
                )
                item["all_panels"] = n // 128
                yield item


def table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def tables(data, records, prior, *, git):
    retrieval_check.provenance(
        data, ev.read(records / "reference.json"), SOURCES, git, builds=(ev.HERE,)
    )
    frozen = ev.read(prior)
    ev.check(
        frozen["verified"]
        == ARCHIVE
        == ev.fingerprint({k: v for k, v in frozen.items() if k != "verified"}),
        "Wrong 40-layer control",
    )
    rows = data["rows"]
    cyclic.validate(frozen["rows"])
    for row, old in zip(rows, frozen["rows"], strict=True):
        _, m, k = cyclic.PARTS[int(old["part"] == "down")]
        sample(row, old, m, k)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        ev.check(a["prior"] == b["prior"], "Unpaired channel priors")
    times = []
    for r, (part, bits) in zip(
        data["streams"],
        ((part, b) for part in cyclic.PARTS for b in (2, 3)),
        strict=True,
    ):
        times.extend(validate_stream(r, part, bits, rows))
    return {"summary": table(list(grouped(rows))), "times": table(times)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--prior", type=Path, default=PRIOR)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    computed = tables(
        ev.read(args.folder / "sample.json"), args.records, args.prior, git=args.git
    )
    for name, body in computed.items():
        path = args.folder / (name + ".csv")
        if args.write:
            path.write_text(body)
        ev.check(path.read_bytes() == body.encode(), "Stale residual table " + name)
    print("Verified 160 paired comparisons, 4 streams and 288 timed graphs")
