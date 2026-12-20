"""Compute energy in 128-row expert stripes, streaming original BF16 on CPU."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np


def scan(root, previous, dest):
    shards = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    ref = json.loads((previous / "fit.json").read_bytes())["rows"]
    manifest = []
    data = bytearray()
    for i in range(80):
        side, m, k = [("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)][i % 2]
        key = f"model.language_model.layers.{i // 2}.mlp.experts.{side}"
        name = shards[key]
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("bad shard")
        with (root / name).open("rb", buffering=0) as f:
            length = struct.unpack("<Q", f.read(8))[0]
            if not 0 < length < 16 * 1024**2:
                raise ValueError("bad header")
            t = json.loads(f.read(length))[key]
            lo, hi = t["data_offsets"]
            if not (
                type(lo) is type(hi) is int
                and lo >= 0
                and hi - lo == 256 * m * k * 2
                and t["dtype"] == "BF16"
                and t["shape"] == [256, m, k]
            ):
                raise ValueError("unexpected BF16 shape")
            f.seek(8 + length + lo)
            h = hashlib.sha256()
            total = 0.0
            stripe = bytearray()
            for _ in range(32):
                b = f.read((hi - lo) // 32)
                h.update(b)
                x = np.frombuffer(b, "<u2").astype("<u4")
                x <<= 16
                y = x.view("<f4")
                np.square(y, out=y)
                rows = y.reshape(-1, 128 * k).sum(axis=1, dtype="<f8")
                if not (np.isfinite(rows).all() and (rows > 0).all()):
                    raise ValueError("bad stripe")
                total += float(rows.sum())
                stripe.extend(rows.tobytes())
            if f.tell() != 8 + length + hi or len(stripe) != 256 * (m // 128) * 8:
                raise ValueError("short stripes")
        anchor = ref[i]
        if not (
            anchor["input"] == h.hexdigest()
            and anchor["side"] == side
            and anchor["layer"] == i // 2
            and abs(1 - total / anchor["energy"]) < 1e-11
        ):
            raise ValueError(
                ("wrong weights", i, h.hexdigest(), total, anchor["energy"])
            )
        data.extend(stripe)
        manifest.append([i, h.hexdigest(), hashlib.sha256(stripe).hexdigest(), total])
        print("stripes", i, len(data), total, flush=True)
    with dest.open("xb") as f:
        f.write(data)
    return manifest


if __name__ == "__main__":
    root, previous, dest = map(Path, sys.argv[1:])
    manifest = scan(root, previous, dest)
    with dest.with_suffix(".json").open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
