"""Study binary rank and sparse BF16 repairs at matched storage. CPU only."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import adaptive_run
import evidence as ev
import numpy as np
import walsh_grid
import weight_repair_check as ck

CHUNK = 6_553_600  # Fixed row count expected by the unmodified replay binary.


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def weights(root, path):
    index = ev.read(root / "model.safetensors.index.json")["weight_map"]
    samples = []
    with path.open("xb") as out:
        for layer in range(40):
            expert = ck.choose(layer)
            for op, (suffix, m, k) in enumerate(ck.GEOMETRY):
                key = f"model.language_model.layers.{layer}.mlp.experts.{suffix}"
                name = index[key]
                ev.check(
                    Path(name).name == name and name.endswith(".safetensors"),
                    "Expected a local shard",
                )
                with (root / name).open("rb", buffering=0) as f:
                    size = struct.unpack("<Q", f.read(8))[0]
                    ev.check(0 < size < 16 * 1024**2, "Unexpected header")
                    meta = json.loads(f.read(size))[key]
                    lo, hi = meta["data_offsets"]
                    n = 2 * m * k
                    ev.check(
                        meta["dtype"] == "BF16"
                        and meta["shape"] == [256, m, k]
                        and type(lo) is type(hi) is int
                        and lo >= 0
                        and hi == lo + 256 * n,
                        "Unexpected tensor",
                    )
                    ev.check(
                        (expert - 3 * layer - op) % 4 >= 2, "Overlaps table training"
                    )
                    f.seek(8 + size + lo + expert * n)
                    buf = f.read(n)
                ev.check(len(buf) == n, "Short read")
                samples.append([layer, expert, op, digest(buf)])
                out.write(buf)
    return samples


def encode(exe, work, b, grid, src, codes):
    # The encoder treats each group of 32 independently. Zero-pad only the
    # last call to the fixed-size panel driver. Drop its extra words.
    book, chunk, words = [work / v for v in ("book", "chunk", "words")]
    walsh_grid.store(book, grid)
    with src.open("rb") as f, codes.open("xb") as out:
        while raw := f.read(2 * CHUNK):
            ev.check(len(raw) % 64 == 0, "Bad lane boundary")
            chunk.write_bytes(raw.ljust(2 * CHUNK, b"\0"))
            subprocess.run(
                [exe, "replay", b, book, chunk, words],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            ev.check(words.stat().st_size == CHUNK // 2, "Short word stream")
            out.write(words.read_bytes()[: len(raw) // 4])
            words.unlink()


def decode(buf, levels, b, shape):
    w = np.frombuffer(buf, dtype="<u4")
    j = np.arange(8, dtype=np.uint32)
    nybble = (w[:, None] >> (4 * j)) & 15
    ev.check(
        not (nybble[:, 7] & 8).any() and not (nybble & (7 ^ ((1 << b) - 1))).any(),
        "Spare bits",
    )
    tags = np.packbits((nybble >> 3).astype("u1"), axis=1, bitorder="little")
    parity = np.array([i.bit_count() & 1 for i in range(8)], dtype="u1")
    table = tags ^ parity[(tags >> 1) & j]
    v = levels[table, nybble & 7]
    return v.reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(shape).copy(order="C")


def fp(x):
    return (x.astype("<u4") << 16).view("<f4")


def rounded(y):
    u = y.view("<u4")
    return ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("<u2")


def binary(y, buf, rank):
    m, k = y.shape
    step = (m + k) // 8 + 2
    for p in range(0, rank * step, step):
        bits = np.unpackbits(
            np.frombuffer(buf[p : p + step - 2], dtype="u1"), bitorder="little"
        )
        signs = np.where(
            bits[:m, None] == bits[None, m:], np.float32(1), np.float32(-1)
        )
        alpha = fp(np.frombuffer(buf[p + step - 2 : p + step], dtype="<u2"))[0]
        y += signs * alpha
    return rounded(y)


def sparse(raw, base, buf):
    n = len(buf) // 4
    pairs = np.frombuffer(buf, dtype="<u2", count=2 * n).reshape(n, 2)
    ev.check(not any(buf[4 * n :]), "Padding")
    dst = base.ravel().copy()
    pos = 0
    for start, end, width in (
        (0, base.size % n, base.size // n + 1),
        (base.size % n, n, base.size // n),
    ):
        size = (end - start) * width
        if size:
            truth = raw.ravel()[pos : pos + size]
            chunk = dst[pos : pos + size]
            peak = np.abs(fp(truth) - fp(chunk)).reshape(-1, width).argmax(1)
            ev.check(np.array_equal(peak, pairs[start:end, 0]), "Wrong sparse index")
            idx = np.arange(end - start) * width + peak
            ev.check(np.array_equal(truth[idx], pairs[start:end, 1]), "Wrong override")
            chunk[idx] = pairs[start:end, 1]
            pos += size
    ev.check(pos == base.size, "Uncovered weights")
    return dst.reshape(base.shape)


def pages(raw, base, buf):
    npages = raw.size // 65536
    counts = np.frombuffer(buf, dtype="<u2", count=npages)
    n = (len(buf) - 2 * npages) // 4
    ev.check(
        int(counts.sum()) == n and not any(buf[2 * npages + 4 * n :]), "Page header"
    )
    pairs = np.frombuffer(buf, dtype="<u2", offset=2 * npages, count=2 * n).reshape(
        n, 2
    )
    absolute = np.repeat(np.arange(npages), counts) * 65536 + pairs[:, 0]
    truth = raw.ravel()
    dst = base.ravel().copy()
    gap = np.abs(fp(truth) - fp(dst))
    threshold = np.partition(gap, -n)[-n]
    larger = np.flatnonzero(gap > threshold)
    equal = np.flatnonzero(gap == threshold)[: n - len(larger)]
    ev.check(
        np.array_equal(np.sort(np.concatenate((larger, equal))), absolute),
        "Page indices",
    )
    ev.check(np.array_equal(truth[absolute], pairs[:, 1]), "Page values")
    dst[absolute] = pairs[:, 1]
    return dst.reshape(raw.shape)


def metrics(truth, dst):
    delta = fp(truth) - fp(dst)
    return {
        "loss": float(np.square(delta, dtype=np.float64).sum()),
        "max": float(np.abs(delta).max()),
        "exact": int(np.count_nonzero(dst == truth)),
        "sha256": digest(dst),
    }


def evaluate(exe, work, src, codes, levels, b, ranks):
    a, b0 = work / "src", work / "base"
    raw = np.frombuffer(src, dtype="<u2")
    m, k = (1024, 2048) if raw.size == 1024 * 2048 else (2048, 512)
    raw = raw.reshape(m, k)
    base = decode(codes, levels, int(b), (m, k))
    a.write_bytes(src)
    b0.write_bytes(base.tobytes())
    args = [exe, str(m), str(k), a, b0, *map(str, ranks)]
    stream = memoryview(subprocess.run(args, check=True, stdout=subprocess.PIPE).stdout)
    record = {
        "energy": float(np.square(fp(raw), dtype=np.float64).sum()),
        "base": metrics(raw, base),
        "words": digest(codes),
        "steps": [],
    }
    y = fp(base)
    prefix = b""
    for rank in ranks:
        row = {}
        n = rank * ((m + k) // 8 + 2)
        for name in ("binary", "sparse", "pages"):
            side, words = stream[:n], stream[n : n + raw.nbytes]
            stream = stream[n + raw.nbytes :]
            if name == "binary":
                ev.check(side[: len(prefix)] == prefix, "Changed prefix")
                out = binary(
                    y, side[len(prefix) :], rank - len(prefix) // ((m + k) // 8 + 2)
                )
                prefix = bytes(side)
            else:
                out = (sparse if name == "sparse" else pages)(raw, base, side)
            ev.check(out.tobytes() == words, "BF16 repair mismatch")
            row[name] = {"side": digest(side), **metrics(raw, out)}
        record["steps"].append(row)
    ev.check(len(stream) == 0, "Trailing words")
    return record


def compile_tools(work):
    out = []
    for name in ("fit_lanes", "weight_repair"):
        exe = work / name
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / (name + ".rs"), "-o", exe],
            check=True,
        )
        out.append(exe)
    return out


def run(root, folder, inputs):
    grid = ck.tables(inputs, git=True)
    header = walsh_grid.header([], "repair")
    data = {
        "model": header["model"],
        "revision": header["revision"],
        "source": {n: adaptive_run.file_hash(ev.HERE / n) for n in ck.SOURCES},
        "parent": grid["verified"],
        "sets": {},
    }
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        encoder, solver = compile_tools(work)
        path = work / "weights"
        data["samples"] = weights(root, path)
        ev.check(ev.fingerprint(data["samples"]) == ck.SAMPLE, "Different experts")
        for b, ranks in ck.RANKS.items():
            item = grid["sets"][b]
            book = item["trials"][item["winner"]]["levels"]
            levels = np.asarray(book, dtype="<u2")
            codes = work / ("codes" + b)
            encode(encoder, work, b, book, path, codes)
            print("encoded", b, adaptive_run.file_hash(codes), flush=True)
            rows = []
            with path.open("rb") as src, codes.open("rb") as idx:
                for layer, expert, op, pin in data["samples"]:
                    _, m, k = ck.GEOMETRY[op]
                    buf = src.read(2 * m * k)
                    ev.check(digest(buf) == pin, "Changed source")
                    rows.append(
                        evaluate(
                            solver, work, buf, idx.read(m * k // 2), levels, b, ranks
                        )
                    )
                    if op and layer % 5 == 4:
                        print("checked", b, layer + 1, flush=True)
                ev.check(not src.read(1) and not idx.read(1), "Trailing samples")
            data["sets"][b] = rows
        data["verified"] = ev.fingerprint(data)
        summary = ck.audit(data, grid, git=True)
        walsh_grid.dump(folder, "result", data)
        walsh_grid.dump(folder, "summary", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=False)
    run(a.root, a.folder, a.inputs)
