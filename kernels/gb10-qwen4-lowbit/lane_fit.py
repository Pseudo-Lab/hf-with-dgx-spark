"""Fit adaptive signed grids and evaluate new expert rows entirely on CPU."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import adaptive_run
import evidence as ev
import lane_fit_check as check
import p4_fit


def prepare(root, folder):
    files = [folder / (n + ".bin") for n in ("fit", "screen", "third", "last")]
    samples = p4_fit.sample(root, files[:2], additional=files[2], fourth=files[3])
    hashes = [adaptive_run.file_hash(path) for path in files]
    ev.check(
        hashes == check.INPUTS and ev.fingerprint(samples) == check.DIGEST,
        "Unexpected weight split",
    )
    return files, {"inputs": hashes, "samples": samples}


def unpack(text):
    rows, book, p4, loss = [], [], [], []
    for line in text.splitlines():
        k, v = line.split(maxsplit=1)
        terms = v.split()
        if k == "book":
            book.append(json.loads(v))
        elif k == "loss":
            loss.append([int(terms[0]), *map(float, terms[1:])])
        elif k == "p4":
            ev.check(int(terms[0]) == len(p4), "Missing P4 matrix")
            p4.append([*map(float, terms[1:]), 0, 0, 0])
        elif k == "row":
            i, p, e, r, odd = terms
            ev.check(int(i) == len(rows), "Missing test matrix")
            rows.append(
                [
                    float(p),
                    float(e),
                    float(r),
                    check.base.SIZES[int(i)] // 8,
                    int(odd),
                    0,
                ]
            )
        else:
            raise ValueError("Unexpected record")
    return rows, book, p4, loss


def run(root, cache, folder):
    cmd = adaptive_run.run_cmd
    rev = cmd("git", "-C", ev.HERE, "rev-parse", "HEAD")
    ev.check(
        not cmd("git", "-C", ev.HERE, "status", "--porcelain", "--", "."),
        "Dirty source",
    )
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        files, d = prepare(root, tmp)
        d.update(
            revision=rev,
            source={k: adaptive_run.file_hash(p) for k, p in check.SOURCES.items()},
            model=ev.REVISION,
            cache=check.base.W3,
            grids={},
            words={},
            rows={},
            trials={},
            compiler=cmd("rustc", "-V"),
        )
        args = ["rustc", "--edition=2021", "-O", ev.HERE / "fit_lanes.rs"]
        subprocess.run([*args, "--test", "-o", tmp / "tests"], check=True)
        subprocess.run([tmp / "tests"], check=True)
        subprocess.run([*args, "-o", tmp / "fit"], check=True)
        for key in check.MODES:
            layout, bits, mode = key.split("-")
            _, _, _, loss = unpack(cmd(tmp / "fit", *files[:2], bits, mode, layout))
            d["trials"][key] = loss
            print("screen", key, loss[-1], flush=True)
        # Select using only the screening set. The row-major alternative
        # is a control, not an option in the lane-aligned device ABI.
        for bits in check.GRIDS:
            key = min(
                (f"lane-{bits}-{i}" for i in range(5)),
                key=lambda k: d["trials"][k][-1][-1],
            )
            ev.check(key == f"lane-{bits}-2", "Different initialization selected")
            words = tmp / f"lanes{bits}.raw"
            rows, book, p4, loss = unpack(
                cmd(tmp / "fit", *files[:2], bits, "2", "lane", files[3], words)
            )
            ev.check(loss[: len(check.STEPS)] == d["trials"][key], "Changed refit")
            d["trials"][key] = loss
            check.grid(bits, book)
            d["grids"][bits] = book
            d["rows"][bits] = rows
            ev.check(
                words.stat().st_size == sum(check.base.SIZES) // 2,
                "Incorrect canonical byte count",
            )
            d["words"][bits] = adaptive_run.file_hash(words)
            if bits == "3":
                d["rows"]["p4"] = p4
        d["rows"]["ring"] = adaptive_run.ring(cache, files[3], split=3)
        d["verified"] = ev.fingerprint(d)
    summary = check.audit(d, git=True)
    for name, data in (("result", d), ("summary", summary)):
        (folder / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(summary["against_ring"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "folder"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    os.umask(0o077)
    a.folder.mkdir(parents=True, exist_ok=False)
    run(a.root, a.cache, a.folder)


if __name__ == "__main__":
    main()
