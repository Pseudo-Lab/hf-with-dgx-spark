"""Fit one byte per 128 expert rows from the checkpoint alone. CPU only."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import matrix_grid_check as control
import mix23_fit
import stripe_grid_check as check


def measure(root, keys, exe, book, threads, i, previous):
    """A .bin book computes only hashes. A .export book also writes a temporary .words file."""
    ev.check(book.suffix in (".bin", ".export"), "Choose digest or export mode")
    train = check.power(previous, i)
    book.write_bytes(
        b"".join(struct.pack("<4H", *row) for row in previous["levels"][i])
    )
    book.with_suffix(".power").write_bytes(struct.pack("<d", train))
    record = mix23_fit.measure(
        root, keys, exe, book, threads, i // 2, i % 2, schemes=["stripe"]
    )
    return record, book.with_suffix(".scales").read_bytes()


def independent(powers, record, scales, train, k, metadata):
    ev.check(len(powers) in (2048 * 8, 4096 * 8), "Wrong stripe count")
    i, raw, sha, total = metadata
    ev.check(
        record["layer"] == i // 2
        and raw == record["input"]
        and sha == hashlib.sha256(powers).hexdigest()
        and abs(total / record["energy"] - 1) < 1e-11,
        "Wrong second pass",
    )
    expected = bytes(
        check.code(e / (128 * k), train) for (e,) in struct.iter_unpack("<d", powers)
    )
    ev.check(scales == expected, "BF16 scale rounding differs")
    return {
        "stripes": sha,
        "scales": hashlib.sha256(scales).hexdigest(),
        "histogram": [scales.count(j) for j in range(256)],
    }


def run(a):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ev.HERE, text=True).strip()

    ev.check(not git("status", "--porcelain", "--", "."), "Use a clean checkout")
    prior, _ = control.verify(a.inputs / "matrix-grid", a.inputs, True)
    keys = ev.read(a.root / "model.safetensors.index.json")["weight_map"]
    powers = a.powers.read_bytes()
    manifest = ev.read(a.powers.with_suffix(".json"))
    ev.check(
        len(powers) == check.BYTES * 8 and len(manifest) == 80,
        "Incomplete energy panel",
    )
    result = {
        "model": ev.REVISION,
        "revision": git("rev-parse", "HEAD"),
        "source": {
            k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest()
            for k in check.SOURCES
        },
        "parent": prior["verified"],
        "rows": [],
    }
    a.folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.folder) as tmp:
        exe = Path(tmp) / "encode"
        book = Path(tmp) / "grid.bin"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / "stripe_grid.rs", "-o", exe],
            check=True,
        )
        for i in range(80):
            row, scales = measure(a.root, keys, exe, book, a.threads, i, prior)
            k = 512 if i % 2 else 2048
            start = (i // 2 * 6144 + i % 2 * 2048) * 8
            ev.check(manifest[i][0] == i, "Different tensor order")
            row.update(
                independent(
                    powers[start : start + len(scales) * 8],
                    row,
                    scales,
                    check.power(prior, i),
                    k,
                    manifest[i],
                )
            )
            check.summary(row, prior["matrices"][i], i)
            result["rows"].append(row)
            print("matrix", i, row["scales"][:10], flush=True)
    result["verified"] = ev.fingerprint(result)
    summary = check.audit(result, prior, True)
    for name, data in (("fit", result), ("summary", summary)):
        with (a.folder / (name + ".json")).open("x") as out:
            json.dump(data, out, allow_nan=False, indent=2)
            out.write("\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "powers", type=Path, help="Binary path and .json sibling from stripe_energy.py"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    run(p.parse_args())
