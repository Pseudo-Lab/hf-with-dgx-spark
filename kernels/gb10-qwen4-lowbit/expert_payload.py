"""Compare Qwen4 tensor contents independently of safetensors header ordering."""

import argparse
import json
from hashlib import sha256
from math import prod
from pathlib import Path

import evidence as ev

BLOCK = 16 << 20
SIZES = {"BF16": 2, "F16": 2, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8}


def signature(tensors, metadata):
    size = 0
    for name, (dtype, shape, count, digest) in tensors.items():
        ev.check(
            name
            and dtype in SIZES
            and isinstance(shape, list)
            and all(type(i) is int and i >= 0 for i in shape)
            and count == SIZES[dtype] * prod(shape),
            "Inconsistent tensor metadata",
        )
        ev.sha(digest)
        size += count
    ev.check(tensors and metadata, "Missing tensors or format")
    return {
        "n": len(tensors),
        "bytes": size,
        "sha256": ev.fingerprint([tensors, metadata]),
    }


def unique(items):
    d = dict(items)
    ev.check(len(d) == len(items), "Repeated header key")
    return d


def from_file(path, control):
    """Read only the local, self-built cache matching a known file digest."""
    size = control["file_bytes"]
    ev.check(path.stat().st_size == size and not path.is_symlink(), "Unexpected file")
    file_hash = sha256()
    with path.open("rb") as f:
        prefix = f.read(8)
        length = int.from_bytes(prefix, "little")
        ev.check(
            0 < length < 2**20 and length + 8 + control["portable_bytes"] == size,
            "Unexpected payload size",
        )
        header = f.read(length)
        file_hash.update(prefix + header)
        info = json.loads(header, object_pairs_hook=unique)
        meta = info.pop("__metadata__")
        entries = {}
        cursor = 0
        for name, r in sorted(info.items(), key=lambda x: x[1]["data_offsets"]):
            start, end = r["data_offsets"]
            ev.check(
                type(start) is int
                and type(end) is int
                and start == cursor <= end <= control["portable_bytes"],
                "Gap or overlap in payload",
            )
            h = sha256()
            while cursor < end:
                chunk = f.read(min(end - cursor, BLOCK))
                ev.check(bool(chunk), "Short payload")
                h.update(chunk)
                file_hash.update(chunk)
                cursor += len(chunk)
            entries[name] = [r["dtype"], r["shape"], end - start, h.hexdigest()]
        ev.check(
            f.read(1) == b"" and file_hash.hexdigest() == control["cache"],
            "Untrusted cache",
        )
    result = signature(entries, meta)
    ev.check(result["bytes"] == control["portable_bytes"], "Wrong byte count")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    a = p.parse_args()
    a.destination.mkdir(parents=True, exist_ok=True)
    for name in ("expert4", "expert35"):
        control = ev.read(a.inputs / "expert-cache" / name / "reload.json")
        path = a.private / "expert-cache" / (name + ".safetensors")
        data = from_file(path, control)
        dest = a.destination / (name + ".json")
        raw = (
            json.dumps(
                {"cache": control["cache"], "tensors": data}, sort_keys=True, indent=2
            )
            + "\n"
        )
        if not dest.exists():
            dest.write_text(raw)
        ev.check(dest.read_text() == raw, "Changed reference")
        print(name, data, flush=True)
