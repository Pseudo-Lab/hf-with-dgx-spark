"""Select eight cheaper Qwen4 layers by fitting every original expert weight."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import mix23_check as check
import walsh_grid


def measure(root, shards, exe, book, threads, i, op, *, schemes=check.SCHEMES):
    side, m, k = check.GEOMETRY[op]
    key = f"model.language_model.layers.{i}.mlp.experts.{side}"
    name = shards[key]
    ev.check(
        Path(name).name == name and name.endswith(".safetensors"), "Local shards only"
    )
    with (root / name).open("rb", buffering=0) as f:
        header = struct.unpack("<Q", f.read(8))[0]
        ev.check(0 < header < 16 * 1024**2, "Bad header")
        data = json.loads(f.read(header))[key]
        lo, hi = data["data_offsets"]
        ev.check(
            type(lo) is type(hi) is int
            and lo >= 0
            and data["dtype"] == "BF16"
            and data["shape"] == [256, m, k]
            and hi - lo == 256 * m * k * 2,
            "Different tensor",
        )
        f.seek(8 + header + lo)
        text = subprocess.check_output(
            [exe, book, str((hi - lo) // 2**20), str(threads)], stdin=f, text=True
        )
        ev.check(f.tell() == 8 + header + hi, "Short read")
    values, source, *hashes = text.splitlines()
    energy, *loss = map(float, values.split())
    return {
        "layer": i,
        "side": side,
        "input": source,
        "energy": energy,
        "candidates": {
            family: {"loss": error, "words": digest}
            for family, error, digest in zip(schemes, loss, hashes, strict=True)
        },
    }


def fit(root, folder, inputs, threads):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ev.HERE, text=True).strip()

    ev.check(not git("status", "--porcelain", "--", "."), "Use a clean checkout")
    books = check.tables(inputs, git=True)
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    data = {
        "model": ev.REVISION,
        "revision": git("rev-parse", "HEAD"),
        "source": {
            k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest()
            for k in check.SOURCES
        },
        "books": ev.fingerprint(books),
        "rows": [],
    }
    folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        exe, book = work / "mix", work / "grids"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / "mix23_fit.rs", "-o", exe],
            check=True,
        )
        walsh_grid.store(book, [r for name in check.SCHEMES for r in books[name]])
        for i in range(40):
            for op in range(2):
                row = measure(root, shards, exe, book, threads, i, op)
                data["rows"].append(row)
                print("encoded", i, op, row["input"][:10], flush=True)
    data["verified"] = ev.fingerprint(data)
    result = check.audit(data, books, git=True)
    walsh_grid.dump(folder, "fit", data)
    walsh_grid.dump(folder, "plan", result)
    print(result["layers"], result["storage"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    a = p.parse_args()
    fit(a.root, a.folder, a.inputs, a.threads)
