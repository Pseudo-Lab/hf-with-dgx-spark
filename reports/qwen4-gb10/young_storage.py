"""Verify storage of a pinned Qwen4 VQ release without downloading weights.

Optional network access retrieves only the inventory, the GGUF v3 header and
directory, then the 768 offsets and first matrix header of each DQVL v4 blob.
Every byte count is stored as an integer. No remote Python or model code runs."""

import argparse
import hashlib
import io
import json
import math
import struct
from pathlib import Path
from urllib import request


def partial(start, count, total):
    end = start + count - 1
    check(0 < count <= HEADER and 0 <= start <= end < total, "Invalid range")
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    url = f"https://huggingface.co/{REPO}/resolve/{SHA}/{GGUF}"
    with request.urlopen(request.Request(url, headers=headers), timeout=35) as r:
        check(
            r.status == 206
            and r.headers.get("Content-Range") == f"bytes {start}-{end}/{total}",
            "Wrong response range",
        )
        data = r.read(count + 1)
    check(len(data) == count, "Incorrect range length")
    return data


REPO = "wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF"
SHA = "a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e"
GGUF = "Qwen4-35B-A3B-1bit.gguf"
HEADER = 10005728
DIRECTORY_SHA = "98b99f45e690554a05dd43f4e06ceac0f2f59d05b63f3fef0a1afffa94b75c20"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def directory(raw, total):
    f = io.BytesIO(raw)

    def take(n):
        check(n <= len(raw) - f.tell(), "Truncated GGUF header")
        return f.read(n)

    def num(token):
        return struct.unpack("<" + token, take(struct.calcsize("<" + token)))[0]

    def string():
        return take(num("Q"))

    def meta(typ):
        forms = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }
        if typ in forms:
            return num(forms[typ])
        if typ == 8:
            return string()
        check(typ == 9, "Unexpected metadata type")
        kind, n = num("I"), num("Q")
        check(n <= 1_000_000, "Large metadata array")
        if kind == 8:
            for _ in range(n):
                string()
        else:
            check(kind in forms, "Unexpected array type")
            take(n * struct.calcsize("<" + forms[kind]))
        return None

    check(take(4) == b"GGUF" and num("I") == 3, "Expected GGUF version 3")
    tensors, items = num("Q"), num("Q")
    check(1 <= tensors <= 65536 and 1 <= items <= 1024, "Unexpected directory size")
    alignment = 32
    keys = set()
    for _ in range(items):
        key = string()
        check(key not in keys, "Duplicate metadata")
        keys.add(key)
        value = meta(num("I"))
        if key == b"general.alignment":
            alignment = value
    check(
        type(alignment) is int
        and 0 < alignment <= 4096
        and alignment & (alignment - 1) == 0,
        "Wrong alignment",
    )
    labels = set()
    rows = []
    for _ in range(tensors):
        name = string().decode("ascii")
        rank = num("I")
        check(
            0 < len(name) <= 64 and 0 < rank <= 4 and name not in labels,
            "Invalid tensor",
        )
        labels.add(name)
        shape = [num("Q") for _ in range(rank)]
        check(all(0 < v <= 1 << 30 for v in shape), "Wrong shape")
        typ, pos = num("I"), num("Q")
        check(pos % alignment == 0, "Misaligned tensor")
        rows.append({"name": name, "shape": shape, "kind": typ, "start": pos})
    offset = math.ceil(f.tell() / alignment) * alignment
    check(offset <= len(raw), "Missing header boundary")
    rows.sort(key=lambda row: row["start"])
    check(rows[0]["start"] == 0, "Unexpected first offset")
    for i, row in enumerate(rows):
        stop = total - offset if i + 1 == len(rows) else rows[i + 1]["start"]
        row["size"] = stop - row["start"]
        check(row["size"] > 0, "Repeated or out-of-range offset")
    return {
        "alignment": alignment,
        "offset": offset,
        "tensors": tensors,
        "items": items,
        "sha256": hashlib.sha256(raw[:offset]).hexdigest(),
        "rows": rows,
    }


WEIGHTS = 40 * 256 * 3 * 2048 * 512
SITE = "https://huggingface.co"
RESTORE = "Qwen4-35B-A3B-1bit-restore-engine/"
CAL = "Qwen4-35B-A3B-1bit-posttrain-cal/"
VISION = "Qwen4-35B-A3B-1bit.vision.gguf"
PLE = "Qwen4-35B-A3B-ple-iq4nl128.engram4"


def sizes():
    url = f"{SITE}/api/models/{REPO}/revision/{SHA}?blobs=true"
    with request.urlopen(url, timeout=30) as r:
        raw = r.read(1_000_001)
    check(len(raw) <= 1_000_000, "Large Hub response")
    info = json.loads(raw)
    check(info["sha"] == SHA and info["id"] == REPO, "Wrong Hub revision")
    files = {row["rfilename"]: row["size"] for row in info["siblings"]}
    check(len(files) == len(info["siblings"]) == 193, "Wrong Hub inventory")
    return files


def inventory(files):
    parts = {}
    for label, selector, count in (
        ("main", GGUF, 1),
        ("vision", VISION, 1),
        ("ple", PLE, 1),
        ("restore", RESTORE, 84),
        ("calibration", CAL, 41),
    ):
        lengths = [
            v
            for k, v in files.items()
            if (k.startswith(selector) if selector.endswith("/") else k == selector)
        ]
        check(
            len(lengths) == count and all(type(v) is int and v > 0 for v in lengths),
            "Wrong Hub file group",
        )
        parts[label] = {"files": count, "bytes": sum(lengths)}
    return parts


def layout(nc):
    """DQVL v4 has one shared codebook per expert and three matrix records."""
    check(nc in (512, 1024), "Unexpected number of centroids")
    bits = nc.bit_length() - 1
    offset = 6160 + 256 * nc * 8
    tab = []
    for _ in range(256):
        for rows, cols in ((512, 2048), (512, 2048), (2048, 512)):
            tab.append(offset)
            record = 32 + rows * (2 + cols // 4 * bits // 8) + 8
            offset += (record + 15) // 16 * 16
    return tuple(tab), offset


def layer(index, header, first, shape, span):
    check(len(header) == 6160 and len(first) == 32, "Incomplete layer metadata")
    check(
        struct.unpack_from("<4sIII", header) == (b"DQVL", 4, index, 256), "Wrong layer"
    )
    nc = struct.unpack_from("<H", first, 6)[0]
    offsets, length = layout(nc)
    check(
        struct.unpack("<4sHHIIIIQ", first)
        == (b"DQV4", 4, nc, 512, 2048, 0, nc.bit_length() - 1, 6160),
        "Unexpected first matrix",
    )
    check(struct.unpack_from("<768Q", header, 16) == offsets, "Wrong matrix offsets")
    check(
        shape == [length] and span == length + 16, "Wrong blob length or outer padding"
    )
    return nc


def inspect(files, read):
    parts = inventory(files)
    total = parts["main"]["bytes"]
    head = read(0, HEADER, total)
    d = directory(head, total)
    rows = d.pop("rows")
    check(
        d["offset"] == len(head) == HEADER and d["sha256"] == DIRECTORY_SHA,
        "Unexpected GGUF directory",
    )
    blobs = {r["name"]: r for r in rows if r["kind"] == 42}
    mtp = [r for r in rows if r["name"].startswith("mtp.")]
    check(len(blobs) == 41 and len(mtp) == 31, "Wrong projection counts")
    digest = hashlib.sha256()
    records = []
    for i in range(41):
        name = (f"blk.{i}" if i < 40 else "mtp.0") + ".ffn_exps_vq.blob"
        r = blobs[name]
        start = r["start"] + HEADER
        hdr = read(start, 6160, total)
        first = struct.unpack_from("<Q", hdr, 16)[0]
        check(first in (1054736, 2103312), "First matrix outside codebook boundary")
        sample = read(start + first, 32, total)
        nc = layer(i, hdr, sample, r["shape"], r["size"])
        digest.update(hdr)
        digest.update(sample)
        records.append({"index": i, "centroids": nc, "bytes": r["shape"][0]})
    return summary(parts, d, records, sum(r["size"] for r in mtp), digest.hexdigest())


def summary(parts, d, records, mtp, digest):
    experts = sum(r["bytes"] for r in records[:40])
    deployed = sum(v["bytes"] for v in parts.values())
    return {
        "repo": REPO,
        "revision": SHA,
        "inventory": parts,
        "deployment_bytes": deployed,
        "gguf_directory": d,
        "sampled_header_bytes": 41 * (6160 + 32),
        "sampled_sha256": digest,
        "mtp_bytes_including_padding": mtp,
        "mtp_blob": records[40],
        "expert_parameters": WEIGHTS,
        "expert_bytes": experts,
        "expert_bits_per_weight": round(8 * experts / WEIGHTS, 10),
        "larger_codebooks": [
            r["index"] for r in records[:40] if r["centroids"] == 1024
        ],
        "text_and_vision_bytes_without_mtp": deployed - mtp,
        "layers": records[:40],
    }


def saved():
    return json.loads(
        Path(__file__).with_name("young-storage.json").read_text(encoding="utf-8")
    )


def validate(out):
    """Offline accounting and structural checks. Only --fetch re-reads the Hub."""
    check(
        out["gguf_directory"]
        == {
            "alignment": 32,
            "offset": HEADER,
            "items": 49,
            "tensors": 975,
            "sha256": DIRECTORY_SHA,
        },
        "Directory evidence",
    )
    check(
        out["sampled_sha256"]
        == "dad982292400a73b7a133d413cc477ffb8f5bd0d696c8957ae95ca763a4050fe",
        "DQVL header evidence",
    )
    check(
        out["inventory"]
        == {
            "main": {"files": 1, "bytes": 12133591328},
            "ple": {"files": 1, "bytes": 10560236576},
            "vision": {"files": 1, "bytes": 893975008},
            "restore": {"files": 84, "bytes": 110175128},
            "calibration": {"files": 41, "bytes": 2621940},
        },
        "Hub file sizes",
    )
    check(
        out["larger_codebooks"] == [*range(8), 11, 15, 19, 23, 27, 31, *range(34, 40)],
        "Layer assignment",
    )
    records = []
    for i in range(41):
        nc = 1024 if i in out["larger_codebooks"] or i == 40 else 512
        records.append({"index": i, "centroids": nc, "bytes": layout(nc)[1]})
    expected = summary(
        out["inventory"],
        out["gguf_directory"],
        records,
        304555040,
        out["sampled_sha256"],
    )
    check(
        json.dumps(out, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "Accounting mismatch",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Read the pinned public Hub inventory and 83 metadata ranges anonymously.",
    )
    args = parser.parse_args()
    out = saved()
    validate(out)
    if args.fetch:
        measured = inspect(sizes(), partial)
        validate(measured)
        check(out == measured, "Hub results changed")
    print(
        "Hub re-read" if args.fetch else "Offline accounting",
        out["deployment_bytes"],
        out["expert_bytes"],
        out["expert_bits_per_weight"],
    )


if __name__ == "__main__":
    main()
