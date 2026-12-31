"""Compare the public NVFP4 recipe's BF16 input to the KREW checkpoint.

The recipe authenticates the 33 old files. Pin the new LFS manifest as
well. Read the contents of the three differing files at both revisions
without importing model code. Only their digests leave the machine.
"""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
from struct import unpack

import evidence as ev

PRIOR = "849378c8db0d4537b7c6731738147378729d8920"
CURRENT = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
RECIPE = "9bc1dab22bda620d0846b2d9d96c153fee1f6b42"
SHARDS = [f"model-{n:05d}-of-00033.safetensors" for n in range(1, 34)]
REPLACEMENTS = dict(
    zip(
        SHARDS[-3:],
        [
            "666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3",
            "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24",
            "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e",
        ],
        strict=True,
    )
)
OLD_MANIFEST = "52b0717b8ea02c1306c84b0c3b64a844a4d79deaa416b7436b33b3c32e851575"
NEW_MANIFEST = "9383cd97adf1a022919e36056eca0f18f2df64e9a5e8402ea2cc6585d1692c79"
INDEX = "model.safetensors.index.json"
TEMPLATE = "tokenizer-compat/chat_template.jinja"
SHARED = {
    INDEX: "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "tokenizer-compat/tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    TEMPLATE: "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
}


def manifest(peer):
    old = ev.read(peer / "recipe/source-sha256.json")
    new = {**old, **REPLACEMENTS}
    ev.check(
        sorted(old) == SHARDS
        and ev.fingerprint(old) == OLD_MANIFEST
        and ev.fingerprint(new) == NEW_MANIFEST,
        "Unexpected source weights",
    )
    return old, new


def shard(path, expected, keys):
    digest = sha256()
    out = {}
    with path.open("rb") as f:
        lead = f.read(8)
        length = unpack("<Q", lead)[0]
        ev.check(2 <= length <= 2**24, "Bad header")
        header = f.read(length)
        digest.update(lead)
        digest.update(header)
        tensors = json.loads(header)
        tensors.pop("__metadata__", None)
        ev.check(tensors.keys() == keys, "Tensor index differs")
        offset = 0
        for key, meta in sorted(
            tensors.items(), key=lambda pair: pair[1]["data_offsets"]
        ):
            start, stop = meta["data_offsets"]
            size = stop - start
            ev.check(
                start == offset
                and size > 0
                and size
                == math.prod(meta["shape"])
                * {"BF16": 2, "F32": 4, "I64": 8}[meta["dtype"]],
                "Invalid offsets or shape",
            )
            value = sha256()
            while offset < stop:
                part = f.read(min(stop - offset, 4 << 20))
                ev.check(part, "Truncated tensor")
                offset += len(part)
                value.update(part)
                digest.update(part)
            out[key] = [meta["dtype"], meta["shape"], size, value.hexdigest()]
        ev.check(
            not f.read(1) and digest.hexdigest() == expected, "Changed source file"
        )
    return out


def compare(peer, prior, current):
    old, new = manifest(peer)
    for path in (prior, current):
        for name, h in SHARED.items():
            ev.check(
                sha256((path / name).read_bytes()).hexdigest() == h, "Changed " + name
            )
    index = ev.read(current / INDEX)["weight_map"]
    ev.check(set(index.values()) == set(old), "Model mapping")
    changes = {}
    checks = {}
    for name in REPLACEMENTS:
        keys = {k for k, v in index.items() if v == name}
        before = shard(prior / name, old[name], keys)
        after = shard(current / name, new[name], keys)
        changed = [k for k in sorted(keys) if before[k] != after[k]]
        for key in changed:
            ev.check(before[key][:3] == after[key][:3], "Tensor layout changed")
            changes[key] = {
                "dtype": before[key][0],
                "shape": before[key][1],
                "size": before[key][2],
                "prior": before[key][-1],
                "current": after[key][-1],
            }
        checks[name] = {
            "tensors": len(keys),
            "payload_bytes": sum(v[2] for v in before.values()),
            "prior": ev.fingerprint(before),
            "current": ev.fingerprint(after),
            "changed": len(changed),
        }
    return {
        "recipe": RECIPE,
        "prior": PRIOR,
        "current": CURRENT,
        "prior_manifest": OLD_MANIFEST,
        "current_manifest": NEW_MANIFEST,
        "shared": SHARED,
        "tags": dict(Counter(k.split(".")[0] for k in index)),
        "identical_shards": len(old) - len(checks),
        "checks": checks,
        "changes": changes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("peer", "prior", "current", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    data = compare(a.peer, a.prior, a.current)
    text = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if a.output.exists():
        ev.check(a.output.read_text() == text, "Saved comparison differs")
    else:
        a.output.write_text(text)
    print(
        ev.fingerprint(data),
        data["tags"],
        "changed",
        len(data["changes"]),
        sum(v["size"] for v in data["changes"].values()),
    )


if __name__ == "__main__":
    main()
