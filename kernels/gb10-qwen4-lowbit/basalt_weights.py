"""Compare vLLM's published Qwen4 revision with the pinned local checkpoint.

Pin LFS SHA-256 values for both snapshots. Validate each file before
comparing per-tensor dtype, shape and payload. Never load remote code.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import evidence as ev

MODEL = "Qwen/Qwen4-35B-A3B"
INDEX = "model.safetensors.index.json"
INDEX_SHA = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
LOCAL = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PUBLIC = "849378c8db0d4537b7c6731738147378729d8920"
FILES = tuple(f"model-{n:05d}-of-00033.safetensors" for n in range(1, 34))
ROOT = ev.OUT.parent / "basalt-quality"
LFS = "58e4a17005ff80e5e444f602c522c7caa27e47b70c49bfdae3bbec36179d2d9f"
COUNTS = {"text": 1102, "vision": 333, "mtp": 31}


def manifest(records):
    ev.check(
        set(records) == {LOCAL, PUBLIC}
        and all(set(files) == set(FILES) for files in records.values())
        and ev.fingerprint(records) == LFS,
        "Wrong snapshot metadata",
    )
    changed = [k for k in FILES if records[LOCAL][k] != records[PUBLIC][k]]
    ev.check(tuple(changed) == FILES[-3:], "Different shards changed")
    return changed


def fetch():
    from huggingface_hub import HfApi

    hub = HfApi(token=False)
    result = {}
    for rev in (LOCAL, PUBLIC):
        info = hub.model_info(MODEL, revision=rev, files_metadata=True)
        ev.check(info.sha == rev, "Incorrect revision")
        result[rev] = {
            x.rfilename: x.lfs.sha256 for x in info.siblings if x.rfilename in FILES
        }
    manifest(result)
    return result


def group(name):
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith("model.visual."):
        return "vision"
    ev.check(
        name.startswith("model.language_model.") or name == "lm_head.weight",
        "Unknown tensor family",
    )
    return "text"


def scan(path, expected):
    """Stream the safetensors file once in offset order, bounding host scratch."""
    digest = hashlib.sha256()
    store = {}
    with path.open("rb") as src:
        prefix = src.read(8)
        n = int.from_bytes(prefix, "little")
        ev.check(0 < n <= 2**20, "Unrecognized header size")
        raw = src.read(n)
        digest.update(prefix + raw)
        desc = json.loads(raw)
        desc.pop("__metadata__", None)
        cursor = 0
        for name, spec in sorted(desc.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            lo, hi = spec["data_offsets"]
            ev.check(
                lo == cursor
                and lo < hi
                and spec["dtype"] in ("BF16", "I64")
                and all(type(d) is int and d > 0 for d in spec["shape"])
                and (2 if spec["dtype"] == "BF16" else 8) * math.prod(spec["shape"])
                == hi - lo,
                "Invalid tensor description",
            )
            value = hashlib.sha256()
            while cursor < hi:
                b = src.read(min(8 << 20, hi - cursor))
                ev.check(b, "Premature end of file")
                cursor += len(b)
                value.update(b)
                digest.update(b)
            store[name] = [spec["dtype"], spec["shape"], value.hexdigest()]
        ev.check(
            not src.read(1) and digest.hexdigest() == expected, "Shard bytes changed"
        )
    return store


def summarize(shards, current, previous):
    changed = manifest(shards)
    ev.check(
        current.keys() == previous.keys() and Counter(map(group, current)) == COUNTS,
        "Incomplete snapshot",
    )
    result = {}
    for role in COUNTS:
        first = {k: v for k, v in current.items() if group(k) == role}
        second = {k: previous[k] for k in first}
        ev.check(
            all(a[:2] == second[k][:2] for k, a in first.items()),
            "Shape or dtype changed",
        )
        diff = {
            k: {"local": first[k][-1], "public": second[k][-1]}
            for k in sorted(first)
            if first[k] != second[k]
        }
        result[role] = {
            "count": len(first),
            "local": ev.fingerprint(first),
            "public": ev.fingerprint(second),
            "bytes": sum(
                (2 if v[0] == "BF16" else 8) * math.prod(v[1]) for v in first.values()
            ),
            "differences": diff,
        }
    return {
        "files": shards,
        "different_files": changed,
        "model": MODEL,
        "index": INDEX_SHA,
        "groups": result,
    }


def evaluate(root, prior, records):
    changed = manifest(records)
    raw = (root / INDEX).read_bytes()
    if (prior / INDEX).is_file():
        ev.check((prior / INDEX).read_bytes() == raw, "Different prior index")
    ev.check(hashlib.sha256(raw).hexdigest() == INDEX_SHA, "Wrong weight index")
    index = json.loads(raw)["weight_map"]
    first = {}
    second = {}
    for k in FILES:
        a = scan(root / k, records[LOCAL][k])
        b = scan(prior / k, records[PUBLIC][k]) if k in changed else a
        ev.check(
            a.keys() == b.keys() == {n for n, v in index.items() if v == k},
            "Changed index",
        )
        first.update(a)
        second.update(b)
        print(k, len(a), sum(a[name] != b[name] for name in a), flush=True)
    return summarize(records, first, second)


def audit(d):
    ev.check(
        ev.fingerprint(d)
        == "bee5453f8a3c39204d613ef1eef65b4e2addaf6fa10cf5ccf5b1bd5e380a99ee",
        "Changed comparison",
    )
    changed = manifest(d["files"])
    ev.check(
        d["model"] == MODEL
        and d["index"] == INDEX_SHA
        and d["different_files"] == changed
        and set(d["groups"]) == set(COUNTS),
        "Changed source",
    )
    for k, v in d["groups"].items():
        ev.sha(v["local"])
        ev.sha(v["public"])
        ev.check(
            v["count"] == COUNTS[k]
            and v["bytes"] > 0
            and (v["local"] == v["public"]) == (not v["differences"]),
            "Invalid family",
        )
        for name, pair in v["differences"].items():
            ev.check(
                group(name) == k and pair["local"] != pair["public"], "Wrong difference"
            )
            ev.sha(pair["local"])
            ev.sha(pair["public"])
    return {k: len(v["differences"]) for k, v in d["groups"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=ROOT / "revisions.json")
    p.add_argument("--root", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--hub", action="store_true")
    args = p.parse_args()
    if args.root is not None:
        ev.check(args.prior is not None, "Supply the three earlier files")
        refs = fetch() if args.hub else ev.read(args.file)["files"]
        measured = evaluate(args.root, args.prior, refs)
        if not args.file.exists():
            audit(measured)
            args.file.write_text(json.dumps(measured, indent=2, allow_nan=False) + "\n")
        ev.check(measured == ev.read(args.file), "Cannot reproduce tensor comparison")
    elif args.hub or args.prior is not None:
        p.error("--hub and --prior require --root")
    print(audit(ev.read(args.file)))


if __name__ == "__main__":
    main()
