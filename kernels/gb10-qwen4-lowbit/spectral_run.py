"""CPU-only spectral pass over every routed BF16 parameter in the pinned checkpoint."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open

import evidence as ev
import spectral_check as check
import spectral_plan as plan


def read(root, files, layer, suffix, shape, digest):
    name = f"model.language_model.layers.{layer}.mlp.experts.{suffix}_proj"
    filename = files[name]
    ev.check(
        Path(filename).name == filename and filename.endswith(".safetensors"),
        "Bad shard",
    )
    with safe_open(root / filename, framework="pt", device="cpu") as handle:
        w = handle.get_tensor(name)
        ev.check(
            w.shape == shape and w.dtype == torch.bfloat16 and w.is_contiguous(),
            "Wrong expert projection",
        )
        # The NumPy array keeps the backing mapping alive.
        raw = w.view(torch.int16).numpy().view(np.uint16)
        ev.check(hashlib.sha256(raw).hexdigest() == digest, "Changed expert bytes")
        return raw


def project(inputs):
    up, down = inputs
    return [plan.measure(x) for x in (up[:512], up[512:], down)]


def layer_stats(root, files, i, hashes, pool):
    up = read(root, files, i, "gate_up", (256, 1024, 2048), hashes[0])
    down = read(root, files, i, "down", (256, 2048, 512), hashes[1])
    return list(pool.map(project, zip(up, down, strict=True)))


def run(a):
    ev.check(
        sys.byteorder == "little"
        and all(
            os.environ.get(k) == "1"
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "Use single-threaded BLAS on a little-endian host",
    )
    ev.check(1 <= a.workers <= 32, "Set 1 to 32 workers")
    torch.set_num_threads(1)
    dest = a.folder / "weights.json"
    ev.check(not dest.exists(), "Choose a fresh output")
    channel = check.original(a.channel)
    files = json.loads((a.root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.HERE, text=True
    ).strip()
    sources = {
        k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest()
        for k in sorted(check.SOURCES)
    }
    ev.check(
        all(
            check.summarize.historical(rev, ev.HERE / k) == v
            for k, v in sources.items()
        ),
        "Use the committed spectral scripts",
    )
    stats = []
    start = perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        for i in range(40):
            digests = channel["rows"][i]["original"]
            values = layer_stats(a.root, files, i, digests, pool)
            stats.append({"layer": i, "stats": values, "original": digests})
            print(i + 1, "of 40", round(perf_counter() - start, 2), flush=True)
    # No text, activations, decoded errors, or task labels enter this choice.
    schedules = plan.schedule([x["stats"] for x in stats])
    data = {
        "model": "Qwen/Qwen4-35B-A3B",
        "revision": ev.REVISION,
        "channel_sha256": check.SHA,
        "settings": plan.SETTINGS,
        "commit": rev,
        "sources": sources,
        "workers": a.workers,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "layers": stats,
        "plans": schedules,
        "seconds": perf_counter() - start,
    }
    data["verified"] = ev.fingerprint(data)
    check.audit(data, channel, True)
    a.folder.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print("verified", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--channel", type=Path, default=check.RAW)
    run(p.parse_args())
