"""Stream a full independent encoding of Qwen4-35B-A3B's 80 expert tensors.

The measurement reads ordinary CPU buffers. It never writes model weights.
The last-minimum variant is an experimental negative control, never a default.
"""

import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import quant_build_check as built
import quant_refit as refit
import quant_refit_order as order

OUT = ev.OUT.parent / "lane-ties.json"
HERE = Path(__file__).resolve().parent
SOURCE = HERE / "lane_ties.rs"
GEOMETRY = (("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512))
NAMES = (
    "tag",
    "reduction",
    "words",
    "digits",
    "level_groups",
    "level_values",
    "table_groups",
    "table_values",
    "last_groups",
    "last_values",
    "tree_groups",
    "tree_values",
)


def refs(git, inputs):
    d = refit.reference(git)
    report = ev.read(inputs / "quant-order.json")
    order.audit(report, d)
    bases = {}
    for b in ("2", "3"):
        row = built.read_data(inputs, "lane-model/model" + b)
        known = ev.read(ev.OUT.parent / "quant-builds.json")
        ev.check(
            built.materials(row, int(b)) == known["models"][b]["words"],
            "Wrong CUDA canonical codes",
        )
        bases[b] = row["matrices"]
    return d, report, bases


def run(binary, book, jobs, handle, n):
    raw = subprocess.check_output(
        [binary, book, str(n), str(jobs)], stdin=handle, text=True
    )
    counts, positions, source, *words = raw.splitlines()
    items = json.loads(counts)
    sites = json.loads(positions)
    ev.check(
        len(items) == 2 and len(words) == 6 and len(sites) == 2,
        "Missing encoder output",
    )
    info = {}
    for i, b in enumerate(("2", "3")):
        info[b] = {
            "first": words[3 * i],
            "last": words[3 * i + 1],
            "tree": words[3 * i + 2],
            "locations": sites[i],
            "counts": dict(zip(NAMES, items[i], strict=True)),
        }
    return {"input": source, "bits": info}


def sample(path, book, exe, jobs, root):
    files, _ = refit.lane_fit.prepare(root, path)
    with files[3].open("rb", buffering=0) as f:
        return run(exe, book, jobs, f, files[3].stat().st_size)


def matrix(exe, book, jobs, root, shards, i):
    layer, op = divmod(i, 2)
    side, m, k = GEOMETRY[op]
    key = f"model.language_model.layers.{layer}.mlp.experts.{side}"
    name = shards[key]
    ev.check(
        Path(name).name == name and name.endswith(".safetensors"), "Local shard only"
    )
    with (root / name).open("rb", buffering=0) as f:
        (size,) = struct.unpack("<Q", f.read(8))
        ev.check(0 < size < 16 * 1024**2, "Invalid header")
        header = json.loads(f.read(size))[key]
        lo, hi = header["data_offsets"]
        ev.check(
            type(lo) is type(hi) is int
            and lo >= 0
            and hi - lo == 512 * m * k
            and header["shape"] == [256, m, k]
            and header["dtype"] == "BF16",
            "Wrong geometry",
        )
        f.seek(8 + size + lo)
        record = run(exe, book, jobs, f, hi - lo)
        ev.check(f.tell() == 8 + size + hi, "Unexpected read size")
    return {"layer": layer, "side": side, **record}


def check_item(row, size):
    ev.sha(row["input"])
    ev.check(row["bits"].keys() == {"2", "3"}, "Missing width")
    for record in row["bits"].values():
        for k in ("first", "last", "tree"):
            ev.sha(record[k])
        c = record["counts"]
        ev.check(
            set(c) == set(NAMES) and all(type(v) is int and v >= 0 for v in c.values()),
            "Invalid counts",
        )
        ev.check(
            max(c["tag"], c["digits"])
            <= c["words"]
            <= min(size, c["tag"] + c["digits"])
            and (record["first"] != record["last"]) == bool(c["words"]),
            "Code counts disagree",
        )
        sites = record["locations"]
        ev.check(
            type(sites) is list
            and len(sites) == c["reduction"]
            and (record["first"] != record["tree"]) == bool(sites)
            and all(type(i) is int and 0 <= i < size for i in sites)
            and sites == sorted(set(sites)),
            "Invalid reduction positions",
        )
        for name, upper in (
            ("level", "words"),
            ("table", "tag"),
            ("last", "words"),
            ("tree", "reduction"),
        ):
            groups, values = c[name + "_groups"], c[name + "_values"]
            ev.check(
                groups <= c[upper] <= size and groups <= values <= 8 * groups,
                "Bad restored counts",
            )


def validate_sample(record, report):
    check_item(record, order.N)
    ev.check(record["input"] == report["sample"], "Wrong held-out sample")
    for b, m in record["bits"].items():
        modes = report["bits"][b]["modes"]
        c = m["counts"]
        ev.check(
            m["first"] == modes["serial"]["sha"]
            and m["last"] == modes["last"]["sha"]
            and m["tree"] == modes["pairwise"]["sha"]
            and [c["words"], c["tag"], c["digits"], c["last_values"]]
            == modes["last"]["counts"]
            and c["reduction"] == modes["pairwise"]["counts"][1]
            and c["tree_values"] == modes["pairwise"]["counts"][-1],
            "Independent sample mismatch",
        )


def validate_matrix(r, i, bases):
    side, m, k = GEOMETRY[i % 2]
    ev.check((r["layer"], r["side"]) == (i // 2, side), "Unexpected matrix")
    check_item(r, 256 * m * k // 8)
    for b, a in r["bits"].items():
        ev.check(
            r["input"] == bases[b][i]["input"]
            and a["first"] == bases[b][i]["canonical"],
            "Different CPU and GPU encoding",
        )


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def measure(root, folder, jobs, lo, hi, reference):
    d, control, bases = reference
    folder.mkdir(parents=True, exist_ok=True)
    ev.check(0 <= lo < hi <= 80 and 1 <= jobs <= 12, "Wrong range or jobs")
    dest = folder / f"part-{lo:02d}-{hi:02d}.json"
    ev.check(not dest.exists(), "Existing part")
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    with tempfile.TemporaryDirectory(dir=folder) as td:
        path = Path(td)
        exe = path / "fit"
        subprocess.run(["rustc", "-O", "--edition=2021", SOURCE, "-o", exe], check=True)
        book = path / "tables.bin"
        book.write_bytes(
            b"".join(
                struct.pack("<H", v)
                for b in ("2", "3")
                for row in d["grids"][b]
                for v in row
            )
        )
        panel = sample(path, book, exe, jobs, root)
        validate_sample(panel, control)
        meta = {
            "jobs": jobs,
            "compiler": subprocess.check_output(["rustc", "-V"], text=True).strip(),
            "rust": refit.sha(SOURCE),
            "driver": refit.sha(Path(__file__)),
            "sample": panel,
            "model": ev.REVISION,
            "fit": d["verified"],
            "order": control["verified"],
        }
        rows = []
        for i in range(lo, hi):
            r = matrix(exe, book, jobs, root, shards, i)
            validate_matrix(r, i, bases)
            rows.append(r)
            print(
                i,
                r["layer"],
                r["side"],
                *[v["counts"]["last_values"] for v in r["bits"].values()],
                flush=True,
            )
    part = {**meta, "matrices": rows}
    write(dest, part | {"verified": ev.fingerprint(part)})


def split_record(obj):
    d = obj.copy()
    ev.check(d.pop("verified") == ev.fingerprint(d), "Changed tie report")
    rows = d.pop("matrices")
    return d, rows


def assemble(folder):
    meta, rows = None, []
    for path in sorted(folder.glob("part-??-??.json")):
        m, batch = split_record(ev.read(path))
        ev.check(meta is None or m == meta, "Mixed runs")
        meta = m
        rows.extend(batch)
    ev.check(len(rows) == 80, "Need all 80 expert matrices")
    data = meta | {"matrices": rows}
    return data | {"verified": ev.fingerprint(data)}


def audit(obj, reference):
    d, control, bases = reference
    m, rows = split_record(obj)
    ev.check(
        m["rust"] == refit.sha(SOURCE)
        and m["driver"] == refit.sha(Path(__file__))
        and m["model"] == ev.REVISION
        and m["fit"] == d["verified"]
        and m["order"] == control["verified"]
        and len(rows) == 80,
        "Wrong build or data",
    )
    validate_sample(m["sample"], control)
    for i, row in enumerate(rows):
        validate_matrix(row, i, bases)
    return {
        b: {k: sum(r["bits"][b]["counts"][k] for r in rows) for k in NAMES}
        for b in ("2", "3")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--measure", type=Path, metavar="SNAPSHOT")
    group.add_argument("--assemble", type=Path, metavar="PARTS")
    p.add_argument("--folder", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=80)
    a = p.parse_args()
    os.umask(0o077)
    reference = refs(a.git, a.inputs)
    if a.measure:
        if not a.folder:
            p.error("specify --folder for parts")
        measure(a.measure, a.folder, a.jobs, a.start, a.stop, reference)
    else:
        if a.assemble and not a.output:
            p.error("specify a new --output for --assemble")
        data = assemble(a.assemble) if a.assemble else ev.read(a.output or OUT)
        print(audit(data, reference))
        if a.assemble:
            write(a.output, data)


if __name__ == "__main__":
    main()
