"""Audit the text-only denominator and GGUF payload cost. Does not read weight data."""

import argparse
import hashlib
import json
from collections import defaultdict
from math import prod
from pathlib import Path

import budgets
import evidence as ev

TEXT = 55_518_065_792
VISION = 446_571_248


def source(root):
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    names = json.loads(index.read_text())["weight_map"]
    result = defaultdict(int)
    for shard in sorted(set(names.values())):
        with safe_open(root / shard, framework="pt") as reader:
            for key in sorted(reader.keys()):
                if key.startswith("mtp."):
                    continue
                data = reader.get_slice(key)
                group = key.split(".")[1 if key.startswith("model.") else 0]
                result[group + "_" + data.get_dtype()] += prod(data.get_shape())
    ev.check(
        result["language_model_BF16"] + result["lm_head_BF16"] == TEXT
        and result["visual_BF16"] == VISION
        and result["language_model_I64"] == 35
        and sum(result.values()) == budgets.PARAMETERS + 35,
        "Qwen4 layout changed",
    )
    return {
        "elements": dict(result),
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
    }


def gguf_totals(root, quant):
    import gguf

    manifest = ev.read(ev.HERE / "fixtures/gguf.json")
    groups = {}
    seen = set()
    disk = 0
    importance = {}
    for i in (1, 2, 3):
        path = root / f"Qwen4-35B-A3B-{quant}-{i:05d}-of-00003.gguf"
        expected = manifest[path.name]
        # Full file hashes are verified by community.py before the runs.
        ev.check(path.stat().st_size == expected["bytes"], "GGUF file size")
        disk += path.stat().st_size
        reader = gguf.GGUFReader(str(path))
        if i == 1:
            for key in ("dataset", "entries_count", "chunks_count"):
                field = reader.fields.get("quantize.imatrix." + key)
                if field is not None:
                    value = field.contents()
                    importance[key] = (
                        Path(value).name if key == "dataset" else int(value)
                    )
        for t in reader.tensors:
            ev.check(t.name not in seen, "Duplicate GGUF tensor")
            seen.add(t.name)
            name = t.name
            if name.startswith("blk."):
                name = "blk.*." + name.split(".", 2)[-1]
            kind = t.tensor_type.name
            row = groups.setdefault(name, {}).setdefault(
                kind, {"count": 0, "elements": 0, "bytes": 0}
            )
            row["count"] += 1
            row["elements"] += int(t.n_elements)
            row["bytes"] += int(t.n_bytes)
        del reader
    values = [row for kinds in groups.values() for row in kinds.values()]
    size = sum(row["bytes"] for row in values)
    total = sum(row["elements"] for row in values)
    ev.check(total == TEXT, "Different text weight count")
    return {
        "disk_bytes": disk,
        "importance_metadata": importance,
        "payload_bytes": size,
        "text_elements": total,
        "tensors": len(seen),
        "bpw": 8 * size / total,
        "groups": groups,
    }


def aligned(nbytes):
    # All local modes leave the visual component unchanged.
    text = nbytes - 2 * VISION - 35 * 8
    return {"text_bytes": text, "text_bpw": 8 * text / TEXT}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    data = {"original": source(a.checkpoint)}
    for name in ("Q2_K", "Q4_K_M"):
        entry = gguf_totals(a.gguf, name)
        print(name, entry["payload_bytes"], entry["bpw"], flush=True)
        data[name] = entry
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
