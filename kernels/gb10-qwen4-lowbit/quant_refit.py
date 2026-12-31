"""Refit Qwen4's lane tables from raw BF16 on two rustc releases.

Offline verification needs only Python, Git (optional), and tracked reports.
The measurement path compiles only the pinned, reviewed local Git sources.
It reads weight rows, never the original table as a fitting input.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import lane_fit
import lane_fit_check as ref

OUT = ev.OUT.parent / "quant-refit.json"
REV = "740ef04a890d1752a0dfa4d4242b3851cba58ccf"
RUST = {
    "6f5da406b56c2db6607202b63daee73aa8c61297": ("1.101.0-nightly", "23.1.3"),
    "995a63205eff9820d50bcdd66137a222c8f67cc2": ("1.102.0-nightly", "23.1.7"),
}
BUILD = {
    "normal": ["-O"],
    "no-auto": ["-Copt-level=3", "-Cno-vectorize-loops", "-Cno-vectorize-slp"],
}


def reference(git):
    d = json.loads((ref.OUT / "result.json").read_bytes())
    ev.check(d["revision"] == REV, "Wrong source revision")
    ref.audit(d, git=git)
    return d


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_version(text):
    items = dict(row.split(": ", 1) for row in text.splitlines()[1:])
    h = items["commit-hash"]
    ev.check(
        h in RUST
        and (items["release"], items["LLVM version"]) == RUST[h]
        and items["host"] == "aarch64-unknown-linux-gnu",
        "Unexpected Rust build",
    )
    return h


def run(*args):
    return subprocess.check_output(args, text=True)


def fit(binary, files, tmp):
    trials = {}
    for key in ref.MODES:
        layout, bits, mode = key.split("-")
        _, _, _, loss = lane_fit.unpack(run(binary, *files[:2], bits, mode, layout))
        trials[key] = loss
        print("fit", key, loss[-1], flush=True)
    refits = {}
    for bits in ("2", "3"):
        keys = [f"lane-{bits}-{n}" for n in range(5)]
        key = min(keys, key=lambda k: trials[k][-1][-1])
        ev.check(key == keys[2], "Lane winner changed")
        path = tmp / ("words" + bits)
        rows, book, _, loss = lane_fit.unpack(
            run(binary, *files[:2], bits, "2", "lane", files[3], path)
        )
        refits[bits] = {
            "winner": key,
            "loss": loss,
            "book": book,
            "words": sha(path),
            "bytes": path.stat().st_size,
            "rows": ev.fingerprint(rows),
        }
        print("refit", bits, loss[-1], refits[bits]["words"], flush=True)
    return {"trials": trials, "refits": refits}


def measure(root, folder, compilers):
    d = reference(True)
    for key in ("p4_fit.py", "lane_fit.py", "lane_fit_check.py", "adaptive_run.py"):
        ev.check(sha(ev.HERE / key) == d["source"][key], "Changed sampler " + key)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=folder) as t:
        home = Path(t)
        for name in ("fit_lanes.rs", "fit_p4.rs"):
            path = home / name
            source = subprocess.check_output(
                [
                    "git",
                    "-C",
                    ev.ROOT,
                    "show",
                    REV + ":" + (ev.HERE / name).relative_to(ev.ROOT).as_posix(),
                ]
            )
            ev.check(
                hashlib.sha256(source).hexdigest() == d["source"][name],
                "Different Rust source",
            )
            path.write_bytes(source)
        files, sample = lane_fit.prepare(root, home)
        data = {
            "revision": REV,
            "model": ev.REVISION,
            "inputs": sample["inputs"],
            "samples": ev.fingerprint(sample["samples"]),
            "script": sha(Path(__file__)),
            "source": d["source"],
            "builds": {},
        }
        for compiler in compilers:
            version = run(compiler, "-Vv")
            h = check_version(version)
            ev.check(h not in data["builds"], "Repeated compiler")
            builds = {}
            for key, flags in BUILD.items():
                print("compile", h, key, flush=True)
                tmp = home / (h + key)
                tmp.mkdir()
                binary = tmp / "fit"
                subprocess.run(
                    [
                        compiler,
                        "--edition=2021",
                        *flags,
                        home / "fit_lanes.rs",
                        "-o",
                        binary,
                    ],
                    check=True,
                )
                builds[key] = dict(
                    flags=flags, binary=sha(binary), **fit(binary, files, tmp)
                )
            data["builds"][h] = {"version": version, "runs": builds}
    data["verified"] = ev.fingerprint(data)
    (folder / OUT.name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


def audit(x, *, git=False):
    d = reference(git)
    ev.check(
        x["verified"]
        == ev.fingerprint({k: v for k, v in x.items() if k != "verified"}),
        "Changed measurements",
    )
    ev.check(
        x["source"] == d["source"]
        and x["revision"] == REV
        and x["model"] == ev.REVISION
        and x["inputs"] == ref.INPUTS
        and x["samples"] == ref.DIGEST
        and x["script"] == sha(Path(__file__)),
        "Incorrect weights or code",
    )
    ev.check(x["builds"].keys() == RUST.keys(), "Missing compiler")
    binaries = set()
    screens = {k: v[: len(ref.STEPS)] for k, v in d["trials"].items()}
    for h, c in x["builds"].items():
        ev.check(
            check_version(c["version"]) == h and c["runs"].keys() == BUILD.keys(),
            "Missing build",
        )
        for key, r in c["runs"].items():
            ev.sha(r["binary"])
            binaries.add(r["binary"])
            ev.check(
                r["flags"] == BUILD[key]
                and ev.fingerprint(r["trials"]) == ev.fingerprint(screens),
                "Different flags or training history",
            )
            ev.check(r["refits"].keys() == ref.GRIDS.keys(), "Missing final grid")
            for b, a in r["refits"].items():
                ref.grid(b, a["book"])
                winner = f"lane-{b}-2"
                ev.check(
                    a["winner"] == winner
                    and ev.fingerprint(a["loss"]) == ev.fingerprint(d["trials"][winner])
                    and a["words"] == ref.WORDS[b]
                    and a["bytes"] == sum(ref.base.SIZES) // 2
                    and a["rows"] == ev.fingerprint(d["rows"][b]),
                    "Different refit",
                )
    ev.check(len(binaries) == len(RUST) * len(BUILD), "Identical executable")
    return len(binaries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--measure", type=Path, metavar="SNAPSHOT")
    p.add_argument("--folder", type=Path)
    p.add_argument("--rustc", type=Path, nargs=2)
    a = p.parse_args()
    os.umask(0o077)
    if a.measure:
        if not a.folder or not a.rustc:
            p.error("measurement needs --folder and two --rustc paths")
        x = measure(a.measure, a.folder, a.rustc)
    else:
        if a.rustc:
            p.error("--rustc requires --measure")
        x = json.loads(((a.folder or OUT.parent) / OUT.name).read_bytes())
    print(audit(x, git=a.git), "builds reproduced both fits")


if __name__ == "__main__":
    main()
