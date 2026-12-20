"""Fit 16 or 128 sign patterns on the same weight-only panels."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adaptive_run
import evidence as ev
import lane_fit
import lane_fit_check as base
import walsh_fit_check as audit


def fit(folder, root, prior, *, expanded=False):
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.HERE, text=True
    ).strip()
    ev.check(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--", "."], cwd=ev.HERE
        ),
        "Dirty source",
    )
    original = ev.read(prior)
    base.audit(original, git=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        files, meta = lane_fit.prepare(root, work)
        if ev.fingerprint(meta["samples"]) != base.DIGEST:
            raise ValueError("Unexpected weight sample")
        result = {
            "model": ev.REVISION,
            "revision": revision,
            "source": {
                f: hashlib.sha256((ev.HERE / f).read_bytes()).hexdigest()
                for f in audit.SOURCES
            },
            "prior": ev.fingerprint(original),
            "inputs": meta["inputs"],
            "sets": {},
        }
        exe = work / "fit"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / "fit_lanes.rs", "-o", exe],
            check=True,
        )
        for bits in ("2", "3"):
            grid = original["grids"][bits]
            values = [v for row in grid for v in row]
            start = work / ("levels" + bits)
            start.write_bytes(struct.pack(f"<{len(values)}H", *values))

            def one(mode, bits=bits, start=start):
                key = mode + bits
                payload = work / key
                text = adaptive_run.run_cmd(
                    exe,
                    "refine",
                    bits,
                    mode,
                    start,
                    files[0],
                    files[1],
                    files[3],
                    payload,
                )
                rows, levels, _, loss = lane_fit.unpack(text)
                return key, {
                    "levels": levels,
                    "trace": loss,
                    "rows": rows,
                    "step": min(loss, key=lambda line: line[2])[0],
                    "words": adaptive_run.file_hash(payload),
                }

            modes = (
                ("same128", "walsh128", "sign128") if expanded else ("same", "walsh")
            )
            # One independent process per pattern. Join before changing
            # label width so the source panels remain identical.
            with ThreadPoolExecutor(max_workers=len(modes)) as pool:
                result["sets"].update(pool.map(one, modes))
    result["verified"] = ev.fingerprint(result)
    summary = audit.audit(result, original, git=True, expanded=expanded)
    for name, data in (("fit", result), ("summary", summary)):
        target = folder / (name + ".json")
        tmp = target.with_suffix(".pending")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=base.OUT / "result.json")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument(
        "--expanded",
        action="store_true",
        help="Compare three policies at seven bits per tag",
    )
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    fit(a.folder, a.root, a.prior, expanded=a.expanded)
