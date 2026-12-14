"""Audit the bytes of pinned RadixArk and GPTQ files without loading GPU weights.

File headers and tensor spans are counted separately. Target text excludes MTP,
vision and integer buffers. The fast W3 path combines a base checkpoint with
additional expert files, so a single served-model bit depth is not inferred.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from math import prod
from pathlib import Path

import budgets
import engines
import evidence as ev
import footprint

MANIFEST = ev.HERE / "fixtures/nv.json"
OUTPUT = ev.OUT.parent / "nv-sizes.json"
DTYPE_BYTES = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4, "U32": 4, "I64": 8}
TARGETS = (engines.HTARGET, engines.VTARGET)
DRAFTS = (engines.HDRAFT, engines.VDRAFT)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def spans(path, kind):
    size = path.stat().st_size
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        ev.check(1 < n <= min(size - 8, 100_000_000), "Header size")
        data = json.loads(f.read(n))
    blocks = []
    for name, item in data.items():
        if name == "__metadata__":
            continue
        begin, end = item["data_offsets"]
        dt = item["dtype"]
        ev.check(
            dt in DTYPE_BYTES and all(type(x) is int and x > 0 for x in item["shape"]),
            "Invalid tensor layout",
        )
        ev.check(
            0 <= begin < end and end - begin == prod(item["shape"]) * DTYPE_BYTES[dt],
            "Inconsistent offsets and shape",
        )
        if kind != "target":
            key = kind
        elif name.startswith("mtp."):
            key = "mtp"
        elif name.startswith("model.visual."):
            key = "vision"
        elif ".mlp.experts." in name:
            key = "experts"
        elif "ngram_embedding" in name:
            key = "ple"
        elif dt == "I64":
            key = "buffers"
        else:
            key = "other"
        blocks.append((begin, end, f"{key}/{dt}"))
    result = Counter()
    previous = 0
    for begin, end, name in sorted(blocks):
        ev.check(begin == previous, "Hole or overlap in tensor data")
        result[name] += end - begin
        previous = end
    ev.check(previous + n + 8 == size, "Incomplete tensor data")
    return result


def scan(base, drafts, w3):
    manifest = ev.read(MANIFEST)
    ev.check(set(manifest) == set(TARGETS + DRAFTS), "Incomplete NVFP4 manifest")
    cache = {}
    raw = {}

    def count(rev, folder, files, kind):
        sums = Counter()
        file_bytes = 0
        ev.check(
            {p.name for p in folder.glob("*.safetensors")} == files.keys(),
            "Wrong shards",
        )
        for name, meta in sorted(files.items()):
            path = folder / name
            stat = path.stat()
            sig = (kind, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if sig not in cache:
                cache[sig] = (digest(path), spans(path, kind))
            sha, groups = cache[sig]
            ev.check(
                sha == meta["sha256"]
                and stat.st_size == meta.get("bytes", stat.st_size),
                f"Artifact mismatch at {name}",
            )
            sums.update(groups)
            file_bytes += stat.st_size
        raw[rev] = {
            "file_bytes": file_bytes,
            "files": len(files),
            "tensors": dict(sums),
        }
        print("checked", rev, len(files), file_bytes, flush=True)

    for rev in TARGETS + DRAFTS:
        root = base if rev in TARGETS else drafts
        count(
            rev,
            root / rev,
            manifest[rev]["files"],
            "target" if rev in TARGETS else "draft",
        )
    ev.check(
        w3.name == engines.FAST_WEIGHTS
        and digest(w3 / "manifest.json") == engines.FAST_MANIFEST,
        "Different W3 list",
    )
    weights = ev.read(w3 / "manifest.json")
    ev.check(weights["target_revision"] == engines.HTARGET, "Wrong W3 base")
    files = {r["file"]: r for r in weights["weights"].values()}
    count(engines.FAST_WEIGHTS, w3, files, "w3")
    return {
        "manifest_sha256": digest(MANIFEST),
        "w3_manifest_sha256": engines.FAST_MANIFEST,
        "script_sha256": digest(Path(__file__)),
        "records": raw,
    }


def summarize(data):
    ev.check(
        data["manifest_sha256"] == digest(MANIFEST)
        and data["w3_manifest_sha256"] == engines.FAST_MANIFEST
        and data["script_sha256"] == digest(Path(__file__)),
        "Different source",
    )
    records = data["records"]
    manifest = ev.read(MANIFEST)
    ev.check(
        set(records) == set(TARGETS + DRAFTS + (engines.FAST_WEIGHTS,)),
        "Incomplete NVFP4 inventory",
    )
    a = manifest[engines.HTARGET]["files"]
    b = manifest[engines.VTARGET]["files"]
    ev.check(a.keys() == b.keys() and len(a) == 11, "Missing target files")
    changed = [name for name in sorted(a) if a[name] != b[name]]
    ev.check(changed == sorted(a)[-2:], "Changed target shard comparison")
    for rev, row in records.items():
        ev.check(
            re.fullmatch("[a-f0-9]{40}", rev)
            and type(row["file_bytes"]) is int
            and all(type(n) is int and n > 0 for n in row["tensors"].values())
            and row["file_bytes"] > sum(row["tensors"].values()),
            "Invalid serialized size",
        )
        if rev != engines.FAST_WEIGHTS:
            files = manifest[rev]["files"]
            ev.check(
                row["files"] == len(files)
                and row["file_bytes"] == sum(x["bytes"] for x in files.values()),
                "Manifest size",
            )
            for item in files.values():
                ev.sha(item["sha256"])
    for rev in DRAFTS:
        ev.check(records[rev]["tensors"] == {"draft/BF16": 790317568}, "DFlash size")
    ev.check(
        manifest[DRAFTS[0]]["files"] == manifest[DRAFTS[1]]["files"],
        "Different draft bytes",
    )
    total = records[TARGETS[0]]["tensors"]
    expected = {
        "experts/U8": budgets.EXPERTS // 2,
        "experts/F8_E4M3": budgets.EXPERTS // 16,
        "experts/F32": 40 * 256 * 3 * 2 * 4,
        "ple/F8_E4M3": budgets.PLE,
        "ple/F32": 4,
        "other/BF16": (footprint.TEXT - budgets.EXPERTS - budgets.PLE) * 2,
        "buffers/I64": 280,
        "vision/BF16": footprint.VISION * 2,
        "mtp/BF16": 1717249536,
    }
    ev.check(
        total == records[TARGETS[1]]["tensors"] == expected, "Changed NVFP4 layout"
    )
    w3 = records[engines.FAST_WEIGHTS]
    ev.check(
        w3["files"] == 80
        and w3["tensors"]
        == {
            "w3/U32": budgets.EXPERTS * 3 // 8,
            "w3/U8": budgets.EXPERTS // 32,
            "w3/F32": budgets.OUTPUT_ROWS * 4,
        },
        "Wrong GPTQ payload",
    )
    text = sum(
        n for k, n in total.items() if k.split("/")[0] in ("experts", "ple", "other")
    )
    experts = sum(n for k, n in total.items() if k.startswith("experts/"))
    added = sum(w3["tensors"].values())
    return {
        "changed_target_shards": changed,
        "source_text_bytes": text,
        "source_text_bpw": text * 8 / footprint.TEXT,
        "source_expert_bytes": experts,
        "source_expert_bpw": experts * 8 / budgets.EXPERTS,
        "gptq_expert_bytes": added,
        "gptq_expert_bpw": added * 8 / budgets.EXPERTS,
        "draft_bytes": records[DRAFTS[0]]["tensors"]["draft/BF16"],
    }


def check(data):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Corrupted NVFP4 sizes",
    )
    current = summarize(data)
    ev.check(current == data["summary"], "Different NVFP4 costs")
    return current


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="?", type=Path, default=OUTPUT)
    cli.add_argument(
        "--scan",
        type=Path,
        nargs=3,
        metavar=("TARGET_SNAPSHOTS", "DRAFT_SNAPSHOTS", "W3"),
    )
    args = cli.parse_args()
    if args.scan:
        if args.path.exists():
            raise ValueError("Choose a fresh audit file")
        data = scan(*args.scan)
        data["summary"] = summarize(data)
        data["verified"] = ev.fingerprint(data)
        args.path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(check(ev.read(args.path)))
