"""Per-matrix signed codebooks. CPU only. Never reads text, labels or logits."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import lane_fit
import matrix_grid_check as check
import mix23_fit
import walsh_grid


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def active(path):
    data = path.read_bytes()
    ev.check(len(data) == 80 * 84 * 8, "Expected 80 compact tables")
    rows = [list(r) for r in struct.iter_unpack("<4H", data)]
    return [rows[i : i + 84] for i in range(0, len(rows), 84)]


def train(work, exe, files, grid, threads):
    start = work / "start"
    walsh_grid.store(start, grid[:84])
    # This subprocess only gets training and selection weights.
    log = subprocess.check_output(
        [exe, "train", start, *files[:2], work, str(threads)], text=True
    )
    rows = {name: {"trace": []} for name in check.MODES}
    scales = []
    for line in log.splitlines():
        kind, k, *items = line.split()
        if kind == "scale":
            ev.check(int(k) == len(scales), "Wrong matrix order")
            scales.append(list(map(float, items)))
        elif kind == "loss":
            rows[k]["trace"].append([int(items[0]), *map(float, items[1:])])
        elif kind == "choice":
            rows[k]["step"] = int(items[0])
            rows[k]["book"] = filehash(work / f"{k}.bin")
        else:
            raise ValueError("Unexpected training record")
    key = check.select(rows)
    return {
        "sets": rows,
        "winner": key,
        "scales": scales,
        "levels": active(work / f"{key}.bin"),
    }


def replay(work, exe, book, src):
    output = work / (book.stem + "-" + src.stem + ".words")
    text = subprocess.check_output([exe, "replay", book, src, output], text=True)
    rows = lane_fit.unpack(text)[0]
    hist = [0] * 84
    raw = output.read_bytes()
    ev.check(len(raw) == 4 * 819200, "Wrong sample size")
    for (word,) in struct.iter_unpack("<I", raw):
        ev.check(not word & 0xC4444444, "Noncanonical selector")
        tag = sum((word >> (3 + 3 * j)) & (1 << j) for j in range(7))
        ev.check(tag < 84, "Unused symbol")
        hist[tag] += 1
    return {"rows": rows, "tags": hist, "words": filehash(output)}


def full(root, work, threads, selected, books):
    # Keep three independent banks unchanged. This verifies projection,
    # byte order, sampling and full code stream digests against an earlier run.
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    exe = work / "full"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--cfg",
            "radix",
            "-O",
            ev.HERE / "mix23_fit.rs",
            "-o",
            exe,
        ],
        check=True,
    )
    result = []
    names = tuple(map(str, check.base.ACTIVE))
    for index, grid in enumerate(selected):
        candidates = books | {"84": check.pad(grid)}
        path = work / "canary"
        walsh_grid.store(
            path,
            [
                r
                for n in check.base.ACTIVE
                for r in candidates[str(n)][: ((n + 15) // 16) * 16]
            ],
        )
        row = mix23_fit.measure(
            root, shards, exe, path, threads, index // 2, index % 2, schemes=names
        )
        result.append(row)
        print("matrix", index, row["input"][:10], flush=True)
    return result


def run(a):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ev.HERE).strip()

    ev.check(not git("status", "--porcelain", "--", "."), "Use a clean checkout")
    anchor, books, ref, plan = check.inputs(a.inputs, True)
    record = {
        "revision": git("rev-parse", "HEAD"),
        "model": ev.REVISION,
        "inputs": check.panel.INPUTS,
        "source": {k: filehash(ev.HERE / k) for k in check.SOURCES},
        "parents": [anchor["verified"], ref["verified"]],
    }
    a.folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.folder) as tmp:
        work = Path(tmp)
        files, _ = lane_fit.prepare(a.root, work)
        exe = work / "train"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / "matrix_grid.rs", "-o", exe],
            check=True,
        )
        record.update(train(work, exe, files, books["84"], a.threads))
        print("selected", record["winner"], flush=True)
        for key, row in record["sets"].items():
            for p, path in zip(check.SPLITS, files[2:], strict=True):
                row[p] = replay(work, exe, work / f"{key}.bin", path)
        check.screen(record, books["84"], ref)
        record["matrices"] = full(a.root, work, a.threads, record["levels"], books)
    record["verified"] = ev.fingerprint(record)
    summary = check.audit(record, (anchor, books, ref, plan), True)
    for name, obj in (("fit", record), ("summary", summary)):
        with (a.folder / (name + ".json")).open("x") as f:
            json.dump(obj, f, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    print(summary["full"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=6)
    run(p.parse_args())
