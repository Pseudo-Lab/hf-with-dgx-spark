"""Offline checks for the fixed 40-layer cyclic weight samples and stream times."""

import argparse
import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import budgets
import cyclic_check as cyclic
import evidence as ev
import footprint
import retrieval_check

OUT = ev.OUT.parent / "residual"
PRIOR = ev.OUT.parent / "ring-pairs" / "sample.json"
ARCHIVE = "ae719d5a32fa3f36755d517ff6a089eb862b8196e3cff8ce10ed13ac5a2d9f88"
SOURCES = cyclic.SOURCES | {
    "residual_run.py",
    "residual_check.py",
    "study.py",
}


@dataclass(frozen=True)
class Protocol:
    # name, number of bases, representation, second fit proposal
    candidates: tuple
    pairs: tuple
    # representation, Triton output, Rust output (same compressed object)
    timed: tuple
    tiles: dict

    @property
    def sources(self):
        return SOURCES | {"budgets.py", "footprint.py"} if self is PARITY else SOURCES

    @property
    def names(self):
        return ("base", "direct", *(c[0] for c in self.candidates))

    @property
    def paths(self):
        paths = {"base": "base", "direct": "direct"}
        for name, jit, rust in self.timed:
            paths[jit] = paths[rust] = name
        return paths

    @property
    def order(self):
        methods = tuple(self.paths)
        forward = tuple(
            p for i in range(len(methods)) for p in methods[i:] + methods[:i]
        )
        return forward + forward[::-1]

    def layout(self, part, bits):
        return {jit: list(self.tiles[part, bits, name]) for name, jit, _ in self.timed}

    def sizes(self, bits, m, k):
        n = m * k
        base = n * bits // 8 + n // 64 + k * 2 + (64 << (2 * bits))
        direct = n * (bits + 1) // 8 + n // 32 + k * 2 + (4096 if bits == 2 else 0)
        extra = {"plain": 18, "trim": 13, "e4": 13, "h16": 12}
        return {
            "base": base,
            "direct": direct,
            **{
                name: base + n // 128 * extra[fmt]
                for name, _, fmt, _ in self.candidates
            },
        }

    def fixed_bytes(self, method):
        # One dictionary shared by all experts, independent of widths.
        return (
            4096
            if any(
                name == method and fmt == "h16" for name, _, fmt, _ in self.candidates
            )
            else 0
        )


# Per-layout geometry fixed on a development sample before collecting times.
SIGNS = Protocol(
    candidates=(
        ("sign", 1, "plain", False),
        ("walsh", 16, "plain", False),
        ("full", 16, "plain", True),
        ("walsh24", 16, "trim", False),
        ("trim", 16, "trim", True),
    ),
    pairs=(
        ("base", "sign"),
        ("sign", "walsh"),
        ("walsh", "full"),
        ("base", "walsh24"),
        ("walsh24", "trim"),
        ("direct", "full"),
        ("direct", "trim"),
    ),
    timed=(("full", "triton", "rust"), ("trim", "triton24", "rust24")),
    tiles={
        ("gate_up", 2, "full"): (4, 256, 4),
        ("gate_up", 3, "full"): (8, 256, 4),
        ("down", 2, "full"): (4, 256, 4),
        ("down", 3, "full"): (8, 256, 8),
        ("gate_up", 2, "trim"): (4, 128, 1),
        ("gate_up", 3, "trim"): (4, 256, 4),
        ("down", 2, "trim"): (4, 128, 1),
        ("down", 3, "trim"): (8, 256, 4),
    },
)

PARITY = Protocol(
    candidates=(
        ("e4initial", 16, "e4", False),
        ("e4", 16, "e4", True),
        ("h16initial", 16, "h16", False),
        ("h16", 16, "h16", True),
    ),
    pairs=(
        ("base", "e4initial"),
        ("e4initial", "e4"),
        ("base", "h16initial"),
        ("h16initial", "h16"),
        ("direct", "e4"),
        ("direct", "h16"),
    ),
    timed=(("e4", "triton_e4", "rust_e4"), ("h16", "triton_h16", "rust_h16")),
    tiles={
        ("gate_up", 2, "e4"): (4, 128, 1),
        ("gate_up", 3, "e4"): (4, 256, 4),
        ("down", 2, "e4"): (8, 256, 8),
        ("down", 3, "e4"): (8, 256, 4),
        ("gate_up", 2, "h16"): (4, 256, 4),
        ("gate_up", 3, "h16"): (4, 256, 4),
        ("down", 2, "h16"): (8, 256, 8),
        ("down", 3, "h16"): (16, 256, 4),
    },
)


def count(x):
    return type(x) is int and x >= 0


def sample(row, frozen, m, k, protocol=SIGNS):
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
    ev.check(set(values) == set(protocol.names), "Missing method")
    base = values["base"]
    ev.check(
        base["bytes"] == frozen["bytes"]
        and row["stable_sha256"] == frozen["stable_sha256"][-1]
        and base["decoded"] == frozen["decoded_sha256"][-1]
        and all(base[k] == frozen[k][-1] for k in ("sse", "weighted_sse")),
        "Changed cyclic decoder or error objective",
    )
    required = protocol.sizes(row["bits"], m, k)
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
        if protocol.fixed_bytes(name):
            ev.check(
                stats["tag"]
                == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "Unexpected H16 side tags",
            )
    ev.check(set(row["eager"]) == set(protocol.paths), "Missing eager path")
    for path, name in protocol.paths.items():
        ev.check(row["eager"][path] == values[name]["decoded"], "Wrong eager decoder")
    ev.check(
        set(row["panels"]) == {f"{a}-{b}" for a, b in protocol.pairs},
        "Missing panel comparison",
    )
    for a, b in protocol.pairs:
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


def validate_stream(stream, part, bits, rows, protocol=SIGNS):
    name, m, k = part
    layout = protocol.layout(name, bits)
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
    gold = {key: [r["eager"][key] for r in matching] for key in protocol.paths}
    ev.check(stream["initial"] == gold == stream["final"], "Changed graph output")
    records = stream["us"]
    ev.check(
        tuple(key for key, t in records) == protocol.order
        and all(ev.finite(t) and t > 0 for _, t in records),
        "Missing or reordered graph timing pairs",
    )
    times = {
        key: [t for method, t in records if key == method] for key in protocol.paths
    }
    durations = {key: median(values) for key, values in times.items()}
    out = []
    for variant, a, b in protocol.timed:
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


def grouped(rows, protocol=SIGNS):
    for bits in (2, 3):
        for part in ("gate_up", "down", "all"):
            take = [r for r in rows if r["bits"] == bits and part in (r["part"], "all")]
            n = sum(r["values"] for r in take)
            for method in protocol.names:
                comps = [r["methods"][method] for r in take]
                total = sum(a["bytes"] for a in comps) + protocol.fixed_bytes(method)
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


def paired(rows, control):
    """Require identical inputs, original estimates and decoded comparisons."""
    for new, old in zip(rows, control, strict=True):
        ev.check(
            all(
                new[k] == old[k]
                for k in (
                    "layer",
                    "part",
                    "bits",
                    "prior",
                    "input_sha256",
                    "stable_sha256",
                )
            )
            and all(new["methods"][k] == old["methods"][k] for k in ("base", "direct")),
            "Unmatched sign and parity runs",
        )
    for bits in (2, 3):
        for part in ("gate_up", "down", "all"):
            take = [
                (c, r)
                for c, r in zip(control, rows, strict=True)
                if r["bits"] == bits and part in ("all", r["part"])
            ]
            for a, b in (
                ("trim", "e4"),
                ("trim", "h16"),
                ("full", "e4"),
                ("full", "h16"),
                ("e4", "h16"),
            ):
                x = [(r if a == "e4" else c)["methods"][a] for c, r in take]
                y = [r["methods"][b] for c, r in take]
                ratio = {}
                for key in ("weighted_sse", "sse"):
                    ratio[key + "_ratio"] = math.fsum(i[key] for i in y) / math.fsum(
                        i[key] for i in x
                    )
                    ratio[key + "_wins"] = sum(
                        i[key] < j[key] for i, j in zip(y, x, strict=True)
                    )
                yield {
                    "bits": bits,
                    "part": part,
                    "control": a,
                    "test": b,
                    "matrices": len(x),
                    "saved_bytes": sum(i["bytes"] for i in x)
                    - sum(i["bytes"] for i in y)
                    - PARITY.fixed_bytes(b),
                    **ratio,
                }


def capacity():
    for bits in (2, 3):
        for e4, h16 in ((0, 0), (120, 0), (112, 0), (0, 120), (26, 94), (0, 105)):
            stats = budgets.parity_storage(bits, e4, h16)
            stats["resident_text_bytes"] = (
                stats["resident_model_bytes"] - 2 * footprint.VISION
            )
            stats["resident_text_bpw"] = (
                8 * stats["resident_text_bytes"] / footprint.TEXT
            )
            yield dict(
                bits=bits,
                e4=e4,
                h16=h16,
                unrefined=120 - e4 - h16,
                **stats,
                margin_bytes=(bits + 1) * budgets.PARAMETERS // 8
                - stats["resident_model_bytes"],
            )


def tables(data, records, prior, *, git, protocol=SIGNS, control=OUT):
    retrieval_check.provenance(
        data,
        ev.read(records / "reference.json"),
        protocol.sources,
        git,
        builds=(ev.HERE,),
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
        sample(row, old, m, k, protocol)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        ev.check(a["prior"] == b["prior"], "Unpaired channel priors")
    times = []
    for r, (part, bits) in zip(
        data["streams"],
        ((part, b) for part in cyclic.PARTS for b in (2, 3)),
        strict=True,
    ):
        times.extend(validate_stream(r, part, bits, rows, protocol))
    results = {"summary": table(list(grouped(rows, protocol))), "times": table(times)}
    if protocol is PARITY:
        previous = ev.read(control / "sample.json")
        tables(previous, records, prior, git=git)
        results["pairs"] = table(list(paired(rows, previous["rows"])))
        results["capacity"] = table(list(capacity()))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--control", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--prior", type=Path, default=PRIOR)
    p.add_argument("--git", action="store_true")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.folder is None:
        args.folder = OUT.parent / "parity" if args.parity else OUT
    computed = tables(
        ev.read(args.folder / "sample.json"),
        args.records,
        args.prior,
        git=args.git,
        control=args.control,
        protocol=PARITY if args.parity else SIGNS,
    )
    for name, body in computed.items():
        path = args.folder / (name + ".csv")
        if args.write:
            path.write_text(body)
        ev.check(path.read_bytes() == body.encode(), "Stale residual table " + name)
    print("Verified 160 paired comparisons, 4 streams and 288 timed graphs")
