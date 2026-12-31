"""Convert Qwen4 routed experts only. No model inputs are read.

Write one private file per layer and a public JSON manifest. The format is
a fixed concatenation of all 256 up matrices and all 256 down matrices in
expert order. Resuming requires the original manifest and its byte hash.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codec

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PROJECTIONS = {"gate_up_proj": (1024, 2048), "down_proj": (2048, 512)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sources():
    return {f: sha((HERE / f).read_bytes()) for f in ("cache.py", "codec.py")}


def layer_bytes(bits):
    return sum(n * k * 256 * bits // 8 for n, k in PROJECTIONS.values())


def out_names(layer):
    return f"layer-{layer:02}.bin", f"layer-{layer:02}.json"


def valid(layer, path, bits):
    name, meta = out_names(layer)
    doc = json.loads((path / meta).read_text())
    f = path / name
    with f.open("rb") as raw:
        if not (
            f.stat().st_size == layer_bytes(bits)
            and doc["sha256"] == hashlib.file_digest(raw, "sha256").hexdigest()
            and doc["layer"] == layer
            and doc["bits"] == bits
            and doc["sources"] == sources()
            and doc["revision"] == REVISION
        ):
            raise ValueError("Stale or damaged private cache")
    return doc


def headroom():
    # Linux guard for long CPU conversions on the same unified-memory host.
    # No dependency on GPU toolkits or devices.
    p = Path("/proc/meminfo")
    if p.exists():
        while True:
            free = int(
                next(
                    line.split()[1]
                    for line in p.read_text().splitlines()
                    if line.startswith("MemAvailable:")
                )
            )
            if free >= 16 * 1024**2:
                break
            time.sleep(3)


def convert(task):
    layer, source, path, bits = task
    name, meta = out_names(layer)
    if (path / meta).exists():
        return valid(layer, path, bits)
    doc = {
        "layer": layer,
        "bits": bits,
        "revision": REVISION,
        "sources": sources(),
        "projections": {},
    }
    dest = path / name
    output = hashlib.sha256()
    start = time.monotonic()
    with dest.open("xb") as fd:
        for key, (n, k) in PROJECTIONS.items():
            input_hash = hashlib.sha256()
            packed_hash = hashlib.sha256()
            l2 = 0.0
            residual = 0.0
            for expert in range(256):
                headroom()
                w = codec.originals(source, layer, expert, key)
                if w.shape != (n, k):
                    raise ValueError("Wrong matrix")
                input_hash.update((w.view(np.uint32) >> 16).astype("<u2").tobytes())
                # Limit the peak memory of each worker. Slices begin and end
                # on distinct 32-row payload groups.
                for start_row in range(0, n, 256):
                    group = w[start_row : start_row + 256]
                    c, s, i, e, _ = codec.weights(group, bits)
                    words, expanded, scales = codec.packed(c, s, bits)
                    actual, observed = codec.decode_payload(words, bits)
                    if not (
                        np.array_equal(actual, expanded)
                        and np.array_equal(scales, observed)
                    ):
                        raise RuntimeError("Packed expert failed to round trip")
                    y = codec.dequant(i, e).astype(np.float64)
                    l2 += float(np.sum(group.astype(np.float64) ** 2))
                    residual += float(np.sum((group - y) ** 2))
                    payload = words.astype("<u4", copy=False).tobytes()
                    packed_hash.update(payload)
                    output.update(payload)
                    fd.write(payload)
                if expert % 64 == 63:
                    print(
                        layer,
                        key,
                        expert + 1,
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
            doc["projections"][key] = {
                "source_sha256": input_hash.hexdigest(),
                "payload_sha256": packed_hash.hexdigest(),
                "sum_squares": l2,
                "squared_error": residual,
                "parameters": n * k * 256,
            }
        fd.flush()
        os.fsync(fd.fileno())
        if fd.tell() != layer_bytes(bits):
            raise ValueError("Truncated output")
    doc["sha256"] = output.hexdigest()
    with (path / meta).open("x") as handle:
        handle.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print("layer", layer, doc["sha256"], round(time.monotonic() - start, 1), flush=True)
    return valid(layer, path, bits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    p.add_argument("--bits", type=int, choices=(3, 4), required=True)
    a = p.parse_args()
    if not __debug__ or a.root.name != REVISION:
        raise ValueError("Use the named HF snapshot, without -O")
    output = a.destination.resolve()
    if output.is_relative_to(HERE) or output.is_relative_to(a.root.resolve()):
        raise ValueError(
            "Choose a private destination outside this example and the source tree"
        )
    output.mkdir(mode=0o700, exist_ok=True, parents=True)
    if output.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    jobs = [(l, a.root, output, a.bits) for l in range(40)]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        records = list(pool.map(convert, jobs))
    manifest = output / "manifest.json"
    text = json.dumps(records, indent=2, allow_nan=False) + "\n"
    if manifest.exists():
        if manifest.read_text() != text:
            raise ValueError("Manifest mismatch")
    else:
        with manifest.open("x") as f:
            f.write(text)
    print(
        "complete", sha(text.encode()), len(records) * layer_bytes(a.bits), flush=True
    )


if __name__ == "__main__":
    main()
