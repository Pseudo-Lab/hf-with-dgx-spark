"""Audit synthetic private-file observations and the known 65-word positive control."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import evidence as ev

OUT = ev.OUT.parent / "synthetic-pages"
SRC = ev.HERE / "studies" / "pages"
PTX = "192efc3bcf64a6fd906ccc0c41ad58ef1e46e9c1ff9e98e692a4f5e39585f55b"
FILES = {
    64: "4ed32fd0e620b588d1b9de8ef867d0e0122ff625d658800bd89c2041cd2ef1df",
    2048: "f4958d5ed1a7fcacd2f8b84059f6f3c746b107d13be386b2cfd6e4dde9a51558",
}
ARMS = ("SPTF", "PTFS", "TFSP", "FSPT", "FTPS", "SFTP", "PSFT", "TPSF")
FIELDS = ("words", "prior", "pieces", "pages", "complete")
ZERO = {**dict.fromkeys(FIELDS, 0), "locations": []}
INJECTED = {
    "words": 65,
    "prior": 64,
    "pieces": 2,
    "pages": 2,
    "complete": 1,
    "locations": [[0, 1, 0], [13568, 64, 64]],
}


def counts(data, size):
    ev.check(
        data.keys() == ZERO.keys()
        and all(type(data[k]) is int and data[k] >= 0 for k in FIELDS),
        "Invalid counter or extra field",
    )
    pieces = data["pieces"]
    pages = data["pages"]
    entries = data["locations"]
    full = data["complete"]
    ev.check(
        pages <= size // 4096
        and pages <= pieces <= 16 * pages
        and full <= pieces
        and len(entries) == min(32, pieces)
        and 0 <= data["prior"] <= data["words"],
        "Invalid changed extent",
    )
    last = -1
    for off, n, k in entries:
        ev.check(
            all(type(x) is int for x in (off, n, k))
            and last < off < size
            and off % 256 == 0
            and 0 < n <= 64
            and 0 <= k <= n
            and (off % 65536 >= 4096 or k == 0),
            "Unexpected segment",
        )
        last = off
    bad = sum(n for _, n, _ in entries)
    prior = sum(k for _, _, k in entries)
    visible = len({pos // 4096 for pos, _, _ in entries})
    hidden = pieces - len(entries)
    hidden_full = full - sum(n == 64 for _, n, _ in entries)
    hidden_partial = hidden - hidden_full
    hidden_bad = data["words"] - bad
    ev.check(
        visible <= pages <= visible + hidden
        and min(hidden_full, hidden_partial) >= 0
        and hidden_partial <= hidden_bad - 64 * hidden_full <= 63 * hidden_partial
        and 0 <= data["prior"] - prior <= hidden_bad,
        "Impossible counter totals",
    )


def audit(path, mib, rounds):
    raw = path.read_bytes()
    head, *rows = [json.loads(x) for x in raw.splitlines()]
    code = {
        k: hashlib.sha256((SRC / k).read_bytes()).hexdigest()
        for k in ("measure.py", "build.sh", "device.rs")
    }
    ev.check(
        head["fs"] == "ext4"
        and head["page"] == 4096
        and head["gpu"] == "NVIDIA GB10"
        and head["cuda"] == "13.0"
        and head["torch"] == "2.14.1+cu130"
        and head["driver_api"] == 13000
        and head["mib"] == mib
        and head["rounds"] == rounds
        and head["direct"] is True
        and head["ptx"] == PTX
        and head["file_sha256"] == FILES[mib]
        and head["sources"] == code,
        "Unexpected inputs or device",
    )
    size = mib << 20
    control = head["injected"]
    for key in ("first", "repeat"):
        counts(control[key], size)
    ev.check(
        control == {"arm": "S", "first": INJECTED, "repeat": ZERO}, "Failed control"
    )
    ev.check(len(rows) == rounds * 4, "Missing read")
    totals = {k: {m: Counter() for m in ("first", "repeat")} for k in ARMS[0]}
    for i, row in enumerate(rows):
        r, j = divmod(i, 4)
        key = ARMS[r % 8][j]
        ev.check(
            row.keys() == {"round", "arm", "first", "repeat"}
            and row["round"] == r
            and row["arm"] == key,
            "Changed rotation",
        )
        for mode in ("first", "repeat"):
            d = row[mode]
            counts(d, size)
            ev.check(key != "S" or d == ZERO, "Staged read changed")
            totals[key][mode].update({k: d[k] for k in FIELDS})
            totals[key][mode]["affected_runs"] += d["words"] > 0
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "pages_per_arm_per_read": size // 4096 * rounds,
        "per_arm": totals,
        "kernel": head["kernel"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    results = {
        "small": audit(a.folder / "small.jsonl", 64, 1),
        "large": audit(a.folder / "pages.jsonl", 2048, 16),
    }
    ev.check(results["small"]["kernel"] == results["large"]["kernel"], "Changed kernel")
    summary = a.folder / "summary.json"
    raw = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        summary.write_text(raw)
    ev.check(summary.read_text() == raw, "Changed private-file results")
    print("2 injected controls and 68 paired synthetic reads verified")


if __name__ == "__main__":
    main()
