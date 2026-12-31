"""Hash all CPU pair assignments, then compare the 80 CUDA projections per width.

The driver sends ordinary file reads, never an address into a mapped checkpoint.
The Rust child returns two panels of canonical words after each input panel.
Only checksums are retained. No GPU, tensor library, or network is needed.
"""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import lane_model_check as lane
import pair_fit_check as fit
import summarize

SOURCES = ("fit_p4.rs", "fit_pairs.rs", "pair_export.py")
BLOCK = 16 << 20
BITS = ("2", "3")


def revision():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=ev.HERE
    ).strip()


def meta(training):
    return {
        "revision": revision(),
        "model": ev.REVISION,
        "training": training["verified"],
        "panel_bytes": BLOCK,
        "sources": {
            k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest() for k in SOURCES
        },
        "compiler": subprocess.check_output(["rustc", "-V"], text=True).strip(),
    }


def location(f, key, shape):
    (width,) = struct.unpack("<Q", f.read(8))
    ev.check(0 < width < 16 << 20, "Invalid shard header")
    row = json.loads(f.read(width))[key]
    lo, hi = row["data_offsets"]
    ev.check(
        row["dtype"] == "BF16"
        and row["shape"] == list(shape)
        and type(lo) is int
        and type(hi) is int
        and lo >= 0
        and hi - lo == 2 * shape[0] * shape[1] * shape[2],
        "Unexpected source extent",
    )
    f.seek(8 + width + lo)
    return hi - lo


def stream(f, n, exe, jobs, tables):
    source = hashlib.sha256()
    outputs = {b: hashlib.sha256() for b in BITS}
    cmd = [exe, "dual", str(n), str(jobs), *tables]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for start in range(0, n, BLOCK):
            width = min(BLOCK, n - start)
            part = f.read(width)
            ev.check(len(part) == width, "Short input")
            source.update(part)
            proc.stdin.write(part)
            proc.stdin.flush()
            for h in outputs.values():
                encoded = proc.stdout.read(width // 4)
                ev.check(len(encoded) == width // 4, "Short CPU stream")
                h.update(encoded)
        proc.stdin.close()
        ev.check(
            not proc.stdout.read(1) and proc.wait() == 0, "Unexpected encoder output"
        )
    return source.hexdigest(), {b: h.hexdigest() for b, h in outputs.items()}


def panel(root, files, i, exe, workers, tables):
    layer = i // 2
    side = list(lane.SHAPES)[i % 2]
    shape = (256, *lane.SHAPES[side])
    key = f"model.language_model.layers.{layer}.mlp.experts.{side}"
    name = files[key]
    ev.check(
        name == Path(name).name and name.endswith(".safetensors"), "Unexpected shard"
    )
    with (root / name).open("rb") as f:
        n = location(f, key, shape)
        src, words = stream(f, n, exe, workers, tables)
    return {
        "layer": layer,
        "side": side,
        "weights": n // 2,
        "input": src,
        "words": words,
    }


def build(tmp, training):
    tables = []
    for b in BITS:
        path = tmp / ("table" + b)
        path.write_bytes(bytes.fromhex(training["sets"][b]["book_le"]))
        tables.append(path)
    args = [
        "rustc",
        "-O",
        "-C",
        "target-cpu=native",
        "--edition=2021",
        ev.HERE / "fit_pairs.rs",
    ]
    subprocess.run([*args, "--test", "-o", tmp / "tests"], check=True)
    subprocess.run([tmp / "tests"], check=True)
    exe = tmp / "encoder"
    subprocess.run([*args, "-o", exe], check=True)
    return exe, tables


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    Path(f.name).replace(path)


def encode(root, workers, path, training, through=80):
    ev.check(1 <= through <= 80, "Expected 1..80 matrices")
    ev.check(1 <= workers <= 64, "Choose 1..64 CPU threads")
    header = meta(training)
    data = {"meta": header, "matrices": []}
    partial = path.with_suffix(".partial")
    if partial.is_file():
        data = ev.read(partial)
        ev.check(
            data["meta"] == header and len(data["matrices"]) <= 80,
            "Different unfinished run",
        )
    ev.check(not path.exists(), "Choose an unused output")
    path.parent.mkdir(parents=True, exist_ok=True)
    files = ev.read(root / "model.safetensors.index.json")["weight_map"]
    with tempfile.TemporaryDirectory() as folder:
        exe, tables = build(Path(folder), training)
        for i in range(len(data["matrices"]), through):
            data["matrices"].append(panel(root, files, i, exe, workers, tables))
            save(partial, data)
            print("CPU", i + 1, flush=True)
    if len(data["matrices"]) != 80:
        return
    data["verified"] = ev.fingerprint(data)
    save(path, data)
    partial.unlink()


def compare(rows, gpu):
    ev.check(len(rows) == 80 and gpu.keys() == set(BITS), "Missing a width or matrix")
    count = 0
    payload = set()
    for i, (row, lo, hi) in enumerate(zip(rows, gpu["2"], gpu["3"], strict=True)):
        side = list(lane.SHAPES)[i % 2]
        m, k = lane.SHAPES[side]
        ev.check(
            row["layer"] == i // 2
            and row["side"] == side
            and row["weights"] == 256 * m * k
            and row["words"].keys() == set(BITS),
            "Wrong matrix",
        )
        count += row["weights"]
        ev.sha(row["input"])
        payload.add(row["input"])
        for bits, record in zip(BITS, (lo, hi), strict=True):
            ev.sha(row["words"][bits])
            payload.add(row["words"][bits])
            ev.check(
                all(record[k] == row[k] for k in ("input", "layer", "side"))
                and record["canonical"] == row["words"][bits],
                "CPU and CUDA differ",
            )
    ev.check(
        count == 32212254720 and len(payload) == 240, "Duplicate or missing inputs"
    )
    return count


def audit(d, root, training, git):
    h = d["meta"]
    ev.check(
        d["verified"] == ev.fingerprint({"meta": h, "matrices": d["matrices"]})
        and h["model"] == ev.REVISION
        and h["compiler"].startswith("rustc ")
        and h["training"] == training["verified"]
        and h["panel_bytes"] == BLOCK
        and h["sources"].keys() == set(SOURCES),
        "Different CPU proof",
    )
    ev.check(
        len(h["revision"]) == 40
        and all(ch in "0123456789abcdef" for ch in h["revision"]),
        "Invalid revision",
    )
    for k, v in h["sources"].items():
        ev.sha(v)
        if git:
            ev.check(
                summarize.historical(h["revision"], ev.HERE / k) == v,
                "Unexpected code revision",
            )
    gpu = {}
    for b in BITS:
        obj = ev.read(root / "pair-model" / f"model{b}.json")
        ev.check(
            obj["verified"]
            == ev.fingerprint({k: v for k, v in obj.items() if k != "verified"})
            and obj["fit"] == h["training"]
            and obj["bits"] == int(b),
            "Different inference record",
        )
        gpu[b] = obj["matrices"]
    return compare(d["matrices"], gpu)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=fit.OUT.parent)
    p.add_argument("--file", type=Path)
    p.add_argument("--encode", type=Path, metavar="CHECKPOINT")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--through",
        type=int,
        default=80,
        help="Save progress after this many of 80 matrices. Repeat with 80 to finish.",
    )
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    training = ev.read(a.inputs / "pair-fit/result.json")
    fit.audit(training, ev.read(a.inputs / "lane-fit/result.json"), git=a.git)
    if a.encode:
        if not a.file or a.file.suffix != ".json":
            p.error("Specify a fresh .json path with --file")
        encode(a.encode, a.workers, a.file, training, a.through)
        return
    path = a.file or a.inputs / "pair-model/cpu.json"
    print(audit(ev.read(path), a.inputs, training, a.git), "expert weights per layout")


if __name__ == "__main__":
    main()
