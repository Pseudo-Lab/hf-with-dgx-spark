"""Keep the reverse BF16 trial with CPU competition and the isolated repeat."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_head_http as head

FINGERPRINTS = (
    "b857ed6606e43b11f790b21a84deefe6fbc9567b7c9270a552f7ac15b1dcee20",
    "ae3ff695e6f25b4035b283f0b47ff0b0d884ef5bd604f9b257061e036f8393f4",
)


def check(source, git):
    records = {}
    builds = []
    for i in head.panels.INDICES:
        doc = head.ev.read(source / "hf-head-http" / head.pf.filename(i))
        build, record = head.audit(doc, source, i, git)
        records[i] = record
        builds.append(build)
    files = [
        source / folder / head.pf.filename(4)
        for folder in ("hf-head-http", "hf-head-repeat")
    ]
    hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in files)
    head.check(
        len(set(hashes)) == 2 and hashes == FINGERPRINTS,
        "The two reverse workers must be different and pinned",
    )
    build, repeat = head.audit(head.ev.read(files[1]), source, 4, git)
    head.check(all(v == build for v in builds), "Mismatched worker builds")
    result = head.compare(records)
    head.check(
        result == head.ev.read(source / "hf-head-http" / "summary.json"),
        "Changed initial summary",
    )
    fresh = head.compare(records | {4: repeat})
    head.check(
        fresh["bf16"]["proof"] == result["bf16"]["proof"], "Repeat changed model output"
    )
    return fresh["bf16"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=head.OUT.parent)
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    print(json.dumps(check(args.inputs, args.git)))
