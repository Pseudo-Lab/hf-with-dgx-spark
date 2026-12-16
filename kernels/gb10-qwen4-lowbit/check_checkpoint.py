"""Audit a local Qwen 4 snapshot before allocating GPU memory.

By default, read every byte and match the pinned Hub blob digests.
--headers-only still checks the index, configuration and tokenizer files.
It does not check weight values or prove that the kernels are compatible.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import evidence as ev
import velo_payload as inventory

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HEADERS = "8d2aad24a0d86eb3b290af7557bc835645b8691b36d2b7486110b6060fe8f4a9"
FILES = "870462eabc060601be8ecc972647574a0a41fd177da90a76d327ae2a49057c9b"
SHARDS = tuple(f"model-{i:05}-of-00033.safetensors" for i in range(1, 34))
INDEX = "model.safetensors.index.json"
SMALL = (
    INDEX,
    "config.json",
    "generation_config.json",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
)


def manifest():
    record = ev.read(inventory.MANIFEST)["original"]
    inventory.validate("original", record)
    ev.check(record["revision"] == REVISION and record["repo"] == REPO, "Wrong model")
    files = record["files"]
    need = {k: files[k] for k in (*SMALL, *SHARDS)}
    ev.check(
        ev.fingerprint(need) == FILES
        and sum(size for size, _ in need.values()) == 113_670_774_138
        and all(len(need[k][1]) == 64 for k in SHARDS),
        "Unexpected original inventory",
    )
    return need


def shard(path, expected, digest):
    with path.open("rb") as handle:
        prefix = handle.read(8)
        size = int.from_bytes(prefix, "little")
        ev.check(len(prefix) == 8 and 0 < size <= 16_777_216, "Invalid header length")
        raw = handle.read(size)
    ev.check(len(raw) == size, "Truncated safetensors header")
    digest.update(prefix)
    digest.update(raw)
    metadata = json.loads(raw)
    metadata.pop("__metadata__", None)
    ev.check(metadata.keys() == expected, "Names differ from the index")
    total = 0
    counts = Counter()
    for item in sorted(metadata.values(), key=lambda r: r["data_offsets"]):
        start, end = item["data_offsets"]
        dtype, shape = item["dtype"], item["shape"]
        element = {"BF16": 2, "I64": 8}[dtype]
        ev.check(
            all(type(d) is int and d >= 0 for d in shape)
            and start == total
            and end - start == element * math.prod(shape),
            "Gap, overlap or incorrect tensor size",
        )
        total = end
        counts[dtype] += 1
    ev.check(total + size + 8 == path.stat().st_size, "Truncated or extra weight data")
    return total, counts


def verify(root, *, headers_only=False):
    files = manifest()
    bad = [
        k
        for k, (size, _) in files.items()
        if not (root / k).is_file() or (root / k).stat().st_size != size
    ]
    ev.check(not bad, "Missing files or incorrect sizes: " + ", ".join(bad))
    for key in SMALL:
        inventory.verify(root / key, files[key])
    index = ev.read(root / INDEX)
    mapping = index["weight_map"]
    ev.check(set(mapping.values()) == set(SHARDS), "Wrong indexed shards")
    digest = hashlib.sha256()
    counts = Counter()
    total = 0
    for key in SHARDS:
        names = {n for n, file in mapping.items() if file == key}
        try:
            size, row = shard(root / key, names, digest)
        except (ValueError, KeyError, TypeError) as cause:
            raise ValueError(f"Invalid {key}: {cause}") from cause
        total += size
        counts.update(row)
    ev.check(
        digest.hexdigest() == HEADERS
        and counts == {"BF16": 1463, "I64": 3}
        and total == index["metadata"]["total_size"] == 113_646_523_896,
        "Unexpected header set",
    )
    if not headers_only:
        for i, key in enumerate(SHARDS, 1):
            inventory.verify(root / key, files[key])
            print(f"Verified {i}/{len(SHARDS)} shards", flush=True)
    return {
        "repository": REPO,
        "revision": REVISION,
        "files": len(files),
        "input_bytes": sum(n for n, _ in files.values()),
        "tensors": dict(counts),
        "tensor_bytes": total,
        "full_weight_hashes": not headers_only,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument(
        "--headers-only", action="store_true", help="Skip weight data hashes"
    )
    a = cli.parse_args()
    try:
        print(
            json.dumps(verify(a.snapshot, headers_only=a.headers_only), sort_keys=True)
        )
    except (OSError, ValueError) as err:
        cli.exit(1, f"Checkpoint audit failed: {err}\n")
