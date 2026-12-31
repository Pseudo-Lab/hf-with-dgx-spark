"""Test whether more weight-only updates after 96 improve seven-bit tags."""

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
import extend_fit_check as audit
import lane_fit
import lane_fit_check as base
import walsh_fit_check as short


def fit(folder, root, prior, reference):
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
    anchor = ev.read(reference)
    short.audit(anchor, original, git=True, expanded=True)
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
            "anchor": anchor["verified"],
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
                    "extend",
                    bits,
                    mode,
                    start,
                    files[0],
                    files[1],
                    files[3],
                    payload,
                    files[2],
                    payload.with_suffix(".prior"),
                    payload.with_suffix(".third"),
                )
                head, tail = text.split("prior\n")
                left, tail = tail.split("third\n")
                right, last = tail.split("last\n")
                lines = head.strip().splitlines()
                closed, when = lines.pop().split()
                loss = lane_fit.unpack("\n".join(lines))[-1]
                old, book, *_ = lane_fit.unpack(left)
                ev.check(
                    book == anchor["sets"][key]["levels"],
                    "Different starting point at 96",
                )
                third = lane_fit.unpack(right)[0]
                rows, levels, *_ = lane_fit.unpack(last)
                return key, {
                    "levels": levels,
                    "stop": [closed, int(when)],
                    "prior": old,
                    "third": third,
                    "prior_words": adaptive_run.file_hash(
                        payload.with_suffix(".prior")
                    ),
                    "third_words": adaptive_run.file_hash(
                        payload.with_suffix(".third")
                    ),
                    "trace": loss,
                    "rows": rows,
                    "step": min(loss, key=lambda line: line[2])[0],
                    "words": adaptive_run.file_hash(payload),
                }

            modes = ("same128", "walsh128", "sign128")
            # One independent process per pattern. Join before changing
            # label width so the source panels remain identical.
            with ThreadPoolExecutor(max_workers=len(modes)) as pool:
                result["sets"].update(pool.map(one, modes))
    result["verified"] = ev.fingerprint(result)
    summary = audit.audit(result, original, anchor, git=True)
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
    p.add_argument("--reference", type=Path, default=short.EXPANDED / "fit.json")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    fit(a.folder, a.root, a.prior, a.reference)
