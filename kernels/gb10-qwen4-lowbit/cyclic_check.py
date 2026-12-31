"""Offline audit of the 40 paired expert samples, using only the stdlib."""

import argparse
import csv
import io
import math
from pathlib import Path

import evidence as ev
import retrieval_check

OUT = ev.OUT.parent / "cyclic"
PARTS = (("gate_up", 1024, 2048), ("down", 2048, 512))
SOURCES = {
    "cyclic_weights.py",
    "cyclic_check.py",
    "record.py",
    "retrieval_check.py",
    "trace_check.py",
    "evidence.py",
    "summarize.py",
    "experiment.py",
}


def index(layer):
    return (73 * layer + 19) % 256


def validate(rows):
    ev.check(len(rows) == 160, "Missing expert")
    for layer in range(40):
        for part, (name, m, k) in enumerate(PARTS):
            begin = layer * 4 + part * 2
            pair = rows[begin : begin + 2]
            n = m * k
            for bits, row in enumerate(pair, start=2):
                ev.check(
                    (row["layer"], row["expert"], row["part"], row["bits"])
                    == (layer, index(layer), name, bits)
                    and row["values"] == n
                    and row["equal_elements"] == n * 4
                    and row["bytes"]
                    == n * bits // 8 + n // 64 + k * 2 + (64 << (2 * bits))
                    and all(
                        type(row[key]) is int and row[key] >= 0
                        for key in (
                            "layer",
                            "expert",
                            "bits",
                            "values",
                            "equal_elements",
                            "bytes",
                            "better",
                            "same",
                            "worse",
                        )
                    )
                    and row["better"] + row["same"] + row["worse"] == n // 128,
                    "Wrong tensor, layout, storage or panel count",
                )
                ev.sha(row["input_sha256"])
                ev.check(len(row["decoded_sha256"]) == 2, "Missing reconstruction")
                for h in row["decoded_sha256"]:
                    ev.sha(h)
                for key in ("", "weighted_"):
                    energy = row[key + "energy"]
                    errors = row[key + "sse"]
                    ev.check(
                        ev.finite(energy)
                        and energy > 0
                        and len(errors) == 2
                        and all(ev.finite(x) and x > 0 for x in errors),
                        "Bad squared error",
                    )
                a, b = row["weighted_sse"]
                ev.check(
                    (row["worse"] or b <= a) and (row["better"] or b >= a),
                    "Contradictory panel counts",
                )
            for key in ("input_sha256", "energy", "weighted_energy"):
                ev.check(pair[0][key] == pair[1][key], "Unpaired weight sample")


def summarize(rows):
    validate(rows)
    for part, _, _ in PARTS:
        for bits in (2, 3):
            take = [r for r in rows if r["part"] == part and r["bits"] == bits]
            values = {
                "part": part,
                "bits": bits,
                **{
                    k: sum(r[k] for r in take)
                    for k in ("values", "equal_elements", "better", "same", "worse")
                },
            }
            for q in ("weighted_", ""):
                energy = math.fsum(row[q + "energy"] for row in take)
                errors = [row[q + "sse"] for row in take]
                a, b = [math.fsum(v) / energy for v in zip(*errors, strict=True)]
                values.update(
                    {
                        q + "open": a,
                        q + "cyclic": b,
                        q + "drop_pct": 100 * (1 - b / a),
                        q + "layers_better": sum(y < x for x, y in errors),
                    }
                )
            yield values


def report(data, folder, git):
    control = ev.read(folder / "reference.json")
    retrieval_check.provenance(data, control, SOURCES, git, builds=(ev.HERE,))
    lines = list(summarize(data["rows"]))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=lines[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    content = report(ev.read(args.folder / "sample.json"), args.records, args.git)
    path = args.folder / "sample.csv"
    if args.write:
        path.write_text(content)
    ev.check(path.read_bytes() == content.encode(), "Stale expert sample table")
    print(content, end="")
