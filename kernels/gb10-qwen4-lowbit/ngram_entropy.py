"""Check the attainable coding rates for the existing Channel4 n-gram symbols.

Only the optional recount needs a cache, rustc and a Linux host. No model code,
activation samples, calibration examples or text are read by this study.
"""

import argparse
import hashlib
import heapq
import json
import math
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "reports/qwen4-gb10/gb10-01"
TARGET = PANEL / "channel4/channel4/target.json"
RECORD = PANEL / "compact-embeddings/w3-counts.json"
RUST = HERE / "studies/entropy/count.rs"
PART = 10_000_224
CODES = PART * 128 * 16
BINS = 4096
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
HASHES = {
    "counter": "3c70e941f3c8edaacc456f8f0c7f7168799debbe2d27ed9a5daa357aa7903c94",
    "cache": "a497f1e51dfa7240256e1733023d1b688d56a79988405e660d68b28e33c714c3",
    "histogram": "0860d57adc7f2f4de37252c90eea79ba1119aa71c7fd173f35dbc48a2bdd0562",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aggregate(raw):
    require(
        hashlib.sha256(raw).hexdigest() == HASHES["histogram"], "Different full counts"
    )
    folds = [[0] * BINS for _ in range(2)]
    for i, row in enumerate(struct.iter_unpack(f"<{BINS}Q", raw)):
        require(sum(row) == PART * 128, "Missing W3 symbols")
        folds[i % 2] = [a + b for a, b in zip(folds[i % 2], row, strict=True)]
    return {"sha256": HASHES, "folds": folds}


def recount(cache):
    target = json.loads(TARGET.read_text())
    require(
        cache.stat().st_size == target["file_bytes"],
        "Expected the original Channel4 cache",
    )
    with cache.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == HASHES["cache"],
            "Different Channel4 weights",
        )
        stream.seek(0)
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        bases = []
        for key, kind, width in (("weight", "I16", 32), ("high", "U8", 16)):
            info = header[PREFIX + key]
            start, end = info["data_offsets"]
            require(
                info["dtype"] == kind
                and info["shape"] == [PART * 16, 16]
                and end - start == width * 16 * PART,
                "Unexpected W3 planes",
            )
            bases.append(str(stream.tell() + start))
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "count"
        subprocess.run(
            ["rustc", "--edition", "2021", "-D", "warnings", "-O", RUST, "-o", exe],
            check=True,
        )
        return aggregate(subprocess.check_output([exe, cache, *bases]))


def reduce_history(flat, states):
    require(states in (1, 4, 16, 64, 512), "Unsupported history")
    out = [[0] * 8 for _ in range(states)]
    for i, x in enumerate(flat):
        out[(i // 8) % states][i % 8] += x
    return out


def lengths(freq):
    """Symbol-level binary Huffman lengths. Break ties by symbol list."""
    queue = [(x, (i,)) for i, x in enumerate(freq)]
    heapq.heapify(queue)
    bits = [0] * len(freq)
    while len(queue) > 1:
        a, s = heapq.heappop(queue)
        b, t = heapq.heappop(queue)
        for i in s + t:
            bits[i] += 1
        heapq.heappush(queue, (a + b, s + t))
    return bits


def rates(train, test):
    terms = []
    bits = total = 0
    for a, b in zip(train, test, strict=True):
        prefix = lengths(a)
        denom = sum(a) + 4
        for x, y, n in zip(a, b, prefix, strict=True):
            terms.append(-y * math.log2((x + 0.5) / denom))
            bits += n * y
            total += y
    return math.fsum(terms) / total, bits / total


def check(d):
    require(
        hashlib.sha256(RUST.read_bytes()).hexdigest() == HASHES["counter"],
        "Changed CPU counter",
    )
    require(
        json.loads(TARGET.read_text())["cache"] == HASHES["cache"], "Different baseline"
    )
    require(
        d.keys() == {"sha256", "folds"} and d["sha256"] == HASHES, "Changed provenance"
    )
    tables = d["folds"]
    require(
        len(tables) == 2
        and all(
            len(row) == BINS
            and all(type(v) is int and v >= 0 for v in row)
            and sum(row) == CODES // 2
            for row in tables
        ),
        "Incomplete or malformed W3 counts",
    )
    buf = b"".join(struct.pack(f"<{BINS}Q", *v) for v in tables)
    require(
        hashlib.sha256(buf).hexdigest()
        == "8d3f7b7205406ad2bd9a50585a6dcf9a8259fb28276f0d5edf5816c116499a94",
        "Changed folded histograms",
    )
    return tables


def report(tables):
    for h in (1, 4, 16, 64, 512):
        a, b = (reduce_history(x, h) for x in tables)
        fwd, prefix0 = rates(a, b)
        rev, prefix1 = rates(b, a)
        avg = (fwd + rev) / 2
        print(
            f"{h:3d}  {fwd:.9f}  {rev:.9f}  {avg:.9f}  {(prefix0 + prefix1) / 2:.9f}  {(3 - avg) * 16:.5f} B/row  {(3 - avg) * CODES / (8 * 2**20):.4f} MiB"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        help="Repeat the full Rust census using the Channel4 safetensors file",
    )
    args = p.parse_args()
    data = json.loads(RECORD.read_text())
    tables = check(data)
    if args.cache:
        require(recount(args.cache) == data, "Different census")
    report(tables)
