"""Replay the #1124 lifetime and cost checks without importing PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PIN = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
SOURCES = {
    "original": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "snapshot": "eb69a396fa3fa657700437fe0c5bfae5d7ea6a46d32f6f5e1f9c487f24ba3ec7",
}
SIZES = [
    ("two", 1, 2, "float32", 1),
    ("hidden", 1, 2048, "bfloat16", 1),
    ("vocab", 1, 248320, "float32", 1),
    ("strided", 1024, 1024, "bfloat16", 2),
    ("attention", 4096, 1024, "bfloat16", 1),
    ("logits", 128, 248320, "float32", 1),
]
MODES = ("shared", "independent", "correct", "overlap", "rebind", "unchecked")
RUNS = 21


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(d):
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def trials(device):
    for rev in SOURCES:
        for kind in MODES:
            yield rev, kind, False
        if device == "cuda":
            for kind in ("correct", "unchecked", "shared"):
                yield rev, kind, True


def trace(record, device, version, case, graph):
    require(
        (record["source"], record["case"], record["graph"]) == (version, case, graph),
        "Wrong trace",
    )
    checked = case != "unchecked"
    copied = checked and version == "snapshot"
    reject = case == "independent" or copied and case != "correct"
    before = []
    if checked:
        before = ["benchmark", "sync"]
        if copied:
            before.extend(["copy", "sync"])
        before += ["reference", "sync", "compare"]
    expected = (
        []
        if reject
        else ["capture"] * (1 + int(checked)) * int(graph)
        + ["host"] * (1 + int(checked))
        + ["device"] * (1 + int(checked)) * int(device == "cuda")
    )
    require(
        record["events"] == before + expected, "Wrong verification or timer sequence"
    )
    verdict = "rejected" if reject else ("verified" if checked else "unchecked")
    require(record["result"] == verdict, "Unexpected verdict")
    require(
        record["released"] == [True] * len(expected),
        "Copy retained into capture or timing",
    )
    require(record["storage"] == ([] if not copied else [8]), "Output clone count")


def cost(row, spec, device):
    name, m, n, dtype, stride = spec
    require(row["spec"] == list(spec), "Unexpected output layout")
    width = 4 if dtype == "float32" else 2
    size = m * n * width
    require(
        row["bytes"] == size and row["stride"] == [n * stride, stride],
        "Copy size or stride",
    )
    require(row["equal"] is True and row["separate"] is True, "Not an independent copy")
    delta = row["allocation"]
    if device == "cuda":
        require(
            type(delta) is int and size <= delta <= size + 2097152,
            "Unexpected live allocation",
        )
        require(row["held_after"] == 0, "Live storage after release")
    else:
        require(
            delta is None and row["held_after"] is None, "No allocator probe on CPU"
        )
    ns = row["elapsed_ns"]
    require(
        len(ns) == RUNS and all(type(t) is int and 0 < t < 5 * 10**9 for t in ns),
        "Unsound duration",
    )
    return {
        "name": name,
        "bytes": size,
        "allocation": delta,
        "p50_us": median(ns) / 1000,
        "p95_us": sorted(ns)[-2] / 1000,
    }


def audit(d, device):
    require(
        d["verified"] == digest({k: v for k, v in d.items() if k != "verified"}),
        "Changed observations",
    )
    require(
        d["device"] == device and d["base"] == PIN and d["runners"] == SOURCES,
        "Unexpected source",
    )
    require(d["collector"] == fingerprint(HERE / "measure.py"), "Changed collector")
    require(d["threads"] == 1 and d["arch"] == "aarch64", "Changed CPU")
    cuda = device == "cuda"
    require(
        d["gpu"] == ("NVIDIA GB10" if cuda else None)
        and d["torch"] == ("2.14.1+cu130" if cuda else "2.14.1+cpu"),
        "Changed PyTorch",
    )
    for r, spec in zip(d["traces"], trials(device), strict=True):
        trace(r, device, *spec)
    return [cost(r, spec, device) for r, spec in zip(d["cost"], SIZES, strict=True)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--device", choices=("cpu", "cuda"))
    a = p.parse_args()
    for key in [a.device] if a.device else ["cpu", "cuda"]:
        d = json.loads((a.folder / (key + ".json")).read_bytes())
        print(key, len(d["traces"]), audit(d, key))
