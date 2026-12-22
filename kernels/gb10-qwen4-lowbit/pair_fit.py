"""Fit short signed vector dictionaries from BF16 weights only, on CPU."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import adaptive_run
import evidence as ev
import lane_fit
import pair_fit_check as check


def seedbook(original, bits):
    rows = original["grids"][str(bits)]
    return b"".join(struct.pack("<H", v) for row in rows for v in row)


def parse(lines, book):
    out = []
    for line in lines.splitlines():
        key, *row = line.split()
        if key == "loss" and len(row) == 3:
            out.append([int(row[0]), float(row[1]), float(row[2])])
        elif key == "selected" and len(row) == 1:
            step = int(row[0])
        else:
            raise ValueError("Unknown fit record")
    return {"step": step, "loss": out, "sha256": hashlib.sha256(book).hexdigest()}


def evaluate(raw):
    rows = []
    for line in raw.splitlines():
        key, i, p, e, r = line.split()
        ev.check(
            key == "matrix" and int(i) == len(rows), "Expected rows in layer order"
        )
        rows.append([float(p), float(e), float(r)])
    return rows


def record(folder, prior, stream, tmp, exe, *, prefit=False):
    cmd = adaptive_run.run_cmd
    rev = cmd("git", "-C", ev.HERE, "rev-parse", "HEAD")
    ev.check(
        not cmd("git", "-C", ev.HERE, "status", "--porcelain", "--", "."),
        "Dirty source",
    )
    d = {
        "source": {k: adaptive_run.file_hash(p) for k, p in check.SOURCES.items()},
        "revision": rev,
        "model": ev.REVISION,
        "compiler": cmd("rustc", "-V"),
        "inputs": [adaptive_run.file_hash(p) for p in stream],
        "anchor": prior["verified"],
        "sets": {},
    }
    ev.check(d["inputs"] == check.scalar.INPUTS, "Changed split")
    check.scalar.audit(prior, git=True)
    for bits in check.BITS:
        key = str(bits)
        seed = tmp / (key + ".bin")
        seed.write_bytes(seedbook(prior, bits))
        candidates = {}
        trials = {}
        for i, mode in enumerate(check.STARTS):
            dst = tmp / f"{bits}-{i}.book"
            if prefit:
                text = dst.with_suffix(".log").read_text()
            else:
                text = cmd(exe, "fit", key, seed, str(i), stream[0], stream[1], dst)
            candidates[mode] = dst
            trials[mode] = parse(text, dst.read_bytes())
            print(bits, mode, trials[mode]["step"], flush=True)
        selected = check.rank(trials)
        book = candidates[selected["seed"]]
        words = tmp / (key + ".raw")
        result = cmd(exe, "score", key, book, stream[3], words)
        ev.check(
            words.stat().st_size == sum(check.scalar.base.SIZES) // 2,
            "Truncated code stream",
        )
        d["sets"][key] = {
            "trials": trials,
            "book_le": book.read_bytes().hex(),
            "rows": evaluate(result),
            "words": adaptive_run.file_hash(words),
        }
    d["verified"] = ev.fingerprint(d)
    summary = check.audit(d, prior, git=True)
    for name, data in (("result", d), ("summary", summary)):
        (folder / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=check.OUT.parent)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    ev.check(not (a.folder / "result.json").exists(), "Choose a clean output folder")
    with tempfile.TemporaryDirectory(dir=a.folder) as td:
        tmp = Path(td)
        files, _ = lane_fit.prepare(a.root, tmp)
        prior = ev.read(a.inputs / "lane-fit/result.json")
        args = ["rustc", "--edition=2021", "-O", ev.HERE / "fit_pairs.rs"]
        subprocess.run([*args, "--test", "-o", tmp / "tests"], check=True)
        subprocess.run([tmp / "tests"], check=True)
        subprocess.run([*args, "-o", tmp / "fit"], check=True)
        record(a.folder, prior, files, tmp, tmp / "fit")


if __name__ == "__main__":
    main()
