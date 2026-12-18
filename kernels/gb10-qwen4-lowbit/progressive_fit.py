"""Refit nested 2/3/4-bit Qwen4 expert tables without calibration or GPU access."""

import argparse
import ast
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import p4_fit

OUT = ev.OUT.parent / "progressive"
WEIGHTS = {
    "two": [1, 0, 0],
    "three": [0, 1, 0],
    "four": [0, 0, 1],
    "three_four": [0, 1, 4],
    "two_four": [1, 0, 16],
    "joint": [1, 4, 16],
    "fine": [1, 4, 64],
}
COUNT = 6_553_600
SPEC = "8d7b1a7cb244636cdd08a161fd786af2cb0ce5994b774b0a4e5968b6f158c5da"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(output, w):
    d = {"weight": w, "training": [], "held": [], "books": {}}
    for line in output.splitlines():
        tag, idx, k, x = line.split(maxsplit=3)
        if tag == "book":
            row = d["books"].setdefault(idx, [])
            ev.check(int(k) == len(row), "Changed codebook order")
            row.append(json.loads(x))
        elif tag == "train":
            p, v = x.split(maxsplit=1)
            ev.check(
                int(idx) == len(d["training"]) and int(k) == COUNT, "Changed fit size"
            )
            d["training"].append([float(p), json.loads(v)])
        else:
            power, other = x.split(maxsplit=1)
            ev.check(
                tag == "held" and int(idx) == len(d["held"]), "Changed validation order"
            )
            err, energy = ast.literal_eval("[" + other.replace("] [", "], [") + "]")
            d["held"].append([int(k), float(power), err, energy])
    return d


def replay(d, src, stream):
    """An independent Python decoder consumes only the specified prefix of each block."""
    values = [v for (v,) in struct.iter_unpack("<H", src)]
    ev.check(len(values) == COUNT, "Short validation data")
    data = stream.read_bytes()
    stride = max(map(int, d["books"])) * 4
    ev.check(len(data) == stride * COUNT // 32, "Missing or appended planes")
    num = [
        struct.unpack("<f", struct.pack("<I", bits << 16))[0] for bits in range(65536)
    ]
    stamps = {}
    for width, levels in d["books"].items():
        bits = int(width)
        high = (1 << (bits - 1)) - 1
        # Copy the first 8, 12 or 16 bytes per group. The suffix is inaccessible.
        raw = b"".join(data[j : j + 4 * bits] for j in range(0, len(data), stride))
        restore = bytearray()
        offset = 0
        for size, power, err, energy in d["held"]:
            a = b = c = 0.0
            for idx in range(size // 32):
                start = offset * bits // 8
                core = int.from_bytes(raw[start : start + 8], "little")
                # Four groups each contain two neighboring columns in each 8-wide stripe.
                mix = core ^ (core >> 16) ^ (core >> 32) ^ (core >> 48)
                sid = sum(
                    (((mix >> (4 * i)) & 15).bit_count() & 1) << i for i in range(4)
                )
                book = levels[sid]
                refine = int.from_bytes(raw[start + 8 : start + 4 * bits], "little")
                for i in range(32):
                    pair = core >> (2 * i) & 3
                    code = (
                        (pair & 1)
                        | ((refine >> i) & 1) << 1
                        | ((refine >> (32 + i)) & 1) << 2
                    )
                    value = book[code & high] | ((pair >> 1) << 15)
                    restore.append(value & 255)
                    restore.append(value >> 8)
                    x = num[values[offset + i]]
                    y = num[value]
                    a += x * x
                    b += (y - x) * (y - x)
                    c += y * y
                offset += 32
            ev.check(
                [a, b, c] == [power, err[bits - 2], energy[bits - 2]],
                "Independent decode disagrees",
            )
        ev.check(offset == COUNT and len(restore) == COUNT * 2, "Missing output")
        stamps[width] = [
            len(raw),
            hashlib.sha256(raw).hexdigest(),
            hashlib.sha256(restore).hexdigest(),
        ]
    return stamps


def run(root):
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / x for x in ("train", "held")]
        p4_fit.sample(root, paths)
        hashes = [digest(p) for p in paths]
        ev.check(hashes == p4_fit.INPUTS, "Different checkpoint rows")
        source = ev.HERE / "progressive.rs"
        out = {"samples": hashes, "source": digest(source), "modes": {}}
        program = Path(tmp) / "fit"
        compile_args = ["rustc", "--edition", "2021", "-O", source]
        subprocess.run([*compile_args, "--test", "-o", program], check=True)
        subprocess.run([program], check=True)
        subprocess.run([*compile_args, "-o", program], check=True)
        src = paths[1].read_bytes()
        for i, (name, w) in enumerate(WEIGHTS.items()):
            path = Path(tmp) / name
            output = subprocess.check_output([program, *paths, str(i), path], text=True)
            item = parse(output, w)
            item["replay"] = replay(item, src, path)
            out["modes"][name] = item
            print("verified", name, item["replay"].keys(), flush=True)
        return out


def audit(data):
    ev.check(
        data["samples"] == p4_fit.INPUTS
        and data["source"] == digest(ev.HERE / "progressive.rs")
        and set(data["modes"]) == set(WEIGHTS),
        "Incorrect inputs, encoder or configuration",
    )
    reference = None
    output = {}
    for name, w in WEIGHTS.items():
        d = data["modes"][name]
        keys = {str(i + 2) for i, v in enumerate(w) if v}
        ev.check(
            d["weight"] == w
            and set(d["books"]) == set(d["replay"]) == keys
            and len(d["training"]) == 17
            and len(d["held"]) == 80,
            "Missing widths or matrices",
        )
        for a, error in d["training"]:
            ev.check(
                ev.finite(a)
                and a == d["training"][0][0] > 0
                and len(error) == 3
                and all(
                    ev.finite(x) and (0 < x < a if active else x == 0)
                    for x, active in zip(error, w, strict=True)
                ),
                "Invalid training pass",
            )
        signature = (d["training"][0][0], [row[1] for row in d["held"]])
        if reference is None:
            reference = signature
        ev.check(reference == signature, "Changed sample energy")
        for j, (n, power, error, energy) in enumerate(d["held"]):
            ev.check(
                n == (32768 if j % 2 else 131072)
                and ev.finite(power)
                and power > 0
                and len(error) == len(energy) == 3
                and all(
                    ev.finite(e)
                    and ev.finite(v)
                    and (0 < e < power and 0 < v < 2 * power if active else e == v == 0)
                    for active, e, v in zip(w, error, energy, strict=True)
                ),
                "Wrong held-out dimensions or distortion",
            )
        out = {}
        for key in sorted(keys):
            levels = d["books"][key]
            bits = int(key)
            size, code, reconstruction = d["replay"][key]
            ev.sha(code)
            ev.sha(reconstruction)
            ev.check(
                len(levels) == 16
                and all(
                    len(x) == 1 << (bits - 1)
                    and all(type(a) is int and 0 < a <= 0x4100 for a in x)
                    for x in levels
                )
                and size == COUNT * bits // 8,
                "Invalid reconstruction table or byte count",
            )
            control = data["modes"][("two", "three", "four")[bits - 2]]
            rows = d["held"]
            err = sum(a[2][bits - 2] for a in rows)
            base = sum(a[2][bits - 2] for a in control["held"])
            p = sum(a[1] for a in rows)
            out[key] = {
                "norm_mse": err / p,
                "power_ratio": sum(a[3][bits - 2] for a in rows) / p,
                "vs_separate_pct": 100 * (err / base - 1),
                "better": sum(
                    a[2][bits - 2] < b[2][bits - 2]
                    for a, b in zip(rows, control["held"], strict=True)
                ),
                "bytes": size,
                "table_bytes": 16 * (1 << bits),
            }
        output[name] = {
            "single_payload": max(v["bytes"] for v in out.values()),
            "table_bytes": sum(v["table_bytes"] for v in out.values()),
            "widths": out,
        }
    ev.check(
        ev.fingerprint(data) == SPEC, "The fitted table or per-matrix evidence changed"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--refit", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = args.folder / "fit.json"
    summary = args.folder / "summary.json"
    ev.check(
        not args.write or args.refit and not path.exists() and not summary.exists(),
        "Refit into a fresh folder",
    )
    d = run(args.refit) if args.refit else ev.read(path)
    stats = audit(d)
    if args.write:
        args.folder.mkdir(parents=True, exist_ok=True)
        for obj, dst in ((d, path), (stats, summary)):
            dst.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    ev.check(
        ev.read(path) == d and ev.read(summary) == stats, "Different replay or summary"
    )
    print(SPEC, stats["joint"])


if __name__ == "__main__":
    main()
