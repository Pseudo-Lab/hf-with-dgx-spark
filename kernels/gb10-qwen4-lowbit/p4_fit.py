"""Reproduce the weight-only P4 dictionary on CPU with stock rustc.

Only fingerprints, distortion statistics and 16x8 reconstruction grids are
retained. Refit in a temporary directory. No calibration inputs or torch.
"""

import argparse
import ast
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import evidence as ev

OUT = ev.OUT.parent / "channel4-fit"
INPUTS = [
    "a546fde2e70b2f181fd34f871bce5d7424265ab708905442b8468742cc05a205",
    "aa22b8381d82ee5a19f8dd09c90ba27d3666d26284f60be2ceb2b1d32977cd91",
]
FIT = "f042d4331d87fee3715d7f426e650c7979defe14d8897c827866a10b2c5e8310"
LABELS = ("gate_up_proj", "down_proj")
PASSES = 16


def sample(root, paths, *, additional=None, fourth=None):
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    ev.check(len(paths) == 2, "Expected two independent panels")
    if additional is not None:
        # The third panel uses a different expert from each quartet, with
        # the same layer, row selection rule and SHA-256 manifest.
        paths = (*paths, additional)
    if fourth is not None:
        ev.check(additional is not None, "Extract the splits in order")
        paths = (*paths, fourth)
    records = []
    with ExitStack() as stack:
        outs = [stack.enter_context(dst.open("xb")) for dst in paths]
        for i in range(40):
            for op, (suffix, m, k) in enumerate(
                (("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512))
            ):
                key = f"model.language_model.layers.{i}.mlp.experts.{suffix}"
                name = index[key]
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError("Local shards only")
                if (root / name).is_symlink() and not (root / name).resolve().is_file():
                    raise ValueError("Missing shard")
                with (root / name).open("rb", buffering=0) as f:
                    (size,) = struct.unpack("<Q", f.read(8))
                    if not 0 < size < 16 * 1024**2:
                        raise ValueError("Check shard header")
                    meta = json.loads(f.read(size))[key]
                    lo, hi = meta["data_offsets"]
                    if not (
                        type(lo) is type(hi) is int
                        and lo >= 0
                        and meta["dtype"] == "BF16"
                        and meta["shape"] == [256, m, k]
                        and hi - lo == 256 * m * k * 2
                    ):
                        raise ValueError("Format or geometry changed")
                    first = (29 * i + op * 13) % 128
                    for split, out in enumerate(outs):
                        part = bytearray()
                        for slot in range(64):
                            expert = 4 * slot + (3 * i + op + split) % 4
                            row = (
                                317 * expert + 71 * i + 127 * op + 211 * slot + 27
                            ) % m
                            if row % 128 == first:
                                row = (row + 1) % m
                            f.seek(8 + size + lo + (expert * m + row) * k * 2)
                            data = f.read(k * 2)
                            if len(data) != k * 2:
                                raise ValueError("Short read")
                            part.extend(data)
                        out.write(part)
                        records.append(
                            [
                                i,
                                suffix,
                                split,
                                len(part),
                                hashlib.sha256(part).hexdigest(),
                            ]
                        )

    return records


def parse(log, mode):
    rows = {"training": [], "held": [], "levels": []}
    for line in log.splitlines():
        name, tag, step, rest = line.split(maxsplit=3)
        ev.check(int(tag) == mode, "Wrong fit mode")
        if name == "levels":
            i, levels = rest.split(maxsplit=1)
            rows["levels"].append([int(step), int(i), json.loads(levels)])
        elif name == "held":
            i, *sums = rest.split()
            rows["held"].append([int(step), int(i), *map(float, sums)])
        elif name == "train":
            n, power, cost = rest.split()
            rows["training"].append([int(step), int(n), float(power), float(cost)])
        else:
            ev.check(name == "total", "Unexpected fit output")
    return rows


def run(root):
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / n for n in ("train", "validation")]
        hashes = sample(root, paths)
        inputs = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        ev.check(inputs == INPUTS, "Weight sample changed")
        fit = Path(tmp) / "fit"
        subprocess.run(
            ["rustc", "-O", "--edition", "2021", ev.HERE / "fit_p4.rs", "-o", fit],
            check=True,
        )
        models = []
        for m in range(3):
            log = subprocess.check_output([fit, *paths, str(m)], text=True)
            models.append(parse(log, m))
    return {"inputs": inputs, "samples": hashes, "fits": models}


def check_grid(levels):
    ev.check(
        len(levels) == 16
        and all(
            len(row) == 8
            and all(type(v) is int and 0 < v < 0x4100 for v in row)
            and sorted(set(row)) == row
            for row in levels
        ),
        "Invalid BF16 levels",
    )
    return hashlib.sha256(
        struct.pack("<128H", *(v for row in levels for v in row))
    ).hexdigest()


def validate(fit, mode):
    train = fit["training"]
    held = fit["held"]
    rows = fit["levels"]
    indices = [i for i in range(80) if mode == 0 or i % 2 + 1 == mode]
    count = (204800, 163840, 40960)[mode]
    ev.check(
        [r[:2] for r in train] == [[i, count] for i in range(PASSES + 1)]
        and len({r[2] for r in train}) == 1
        and all(
            len(r) == 4
            and ev.finite(r[2])
            and r[2] > 0
            and ev.finite(r[3])
            and 0 < r[3] < 1
            for r in train
        ),
        "Invalid training sequence",
    )
    ev.check(
        [r[:2] for r in held] == [[i, j] for i in (0, PASSES) for j in indices]
        and all(
            len(r) == 5 and all(ev.finite(x) and x > 0 for x in r[2:]) and r[3] < r[2]
            for r in held
        ),
        "Invalid held rows",
    )
    ev.check(
        [r[:2] for r in rows] == [[i, j] for i in (0, PASSES) for j in range(16)]
        and all(len(r) == 3 for r in rows),
        "Invalid scale order",
    )
    base = [v[2] for v in rows[:16]]
    new = [v[2] for v in rows[16:]]
    check_grid(base)
    digest = check_grid(new)
    before = {r[1]: r[2:] for r in held if r[0] == 0}
    after = {r[1]: r[2:] for r in held if r[0] == PASSES}
    ev.check(all(before[j][0] == after[j][0] for j in indices), "Wrong denominator")
    return base, before, after, digest


def combined(weights, selected):
    vals = [weights[i] for i in sorted(selected)]
    total, error, restored = map(math.fsum, zip(*vals, strict=True))
    return {
        "matrices": len(vals),
        "power": total,
        "error": error,
        "normalized_sse": error / total,
        "energy_ratio": restored / total,
    }


def round_bf16(x):
    raw = struct.unpack("<I", struct.pack("<f", x))[0]
    return (raw + 32767 + (raw >> 16 & 1)) >> 16


def audit(data):
    ev.check(data["inputs"] == INPUTS and len(data["fits"]) == 3, "Changed fit data")
    samples = data["samples"]
    expected = [
        [i, key, j, 128 * (2048 if side == 0 else 512)]
        for i in range(40)
        for side, key in enumerate(LABELS)
        for j in range(2)
    ]
    ev.check([r[:-1] for r in samples] == expected, "Wrong sample shapes")
    for item in samples:
        ev.sha(item[-1])
    ev.check(
        len({r[-1] for r in samples}) == 160
        and hashlib.sha256((json.dumps(samples, indent=2) + "\n").encode()).hexdigest()
        == "e56cbe7b9214a4ddc7f7e696fd822c2c20374aca9d09cf68224bfcfa29a22e88",
        "Different weight samples",
    )
    base, old, shared, digest = validate(data["fits"][0], 0)
    up, old0, left, _ = validate(data["fits"][1], 1)
    down, old1, right, _ = validate(data["fits"][2], 2)
    ev.check(
        up == down == base and old == old0 | old1 and digest == FIT,
        "Different P4 controls",
    )
    ev.check(
        base
        == [
            [round_bf16(a * b / 65536) for a in (4, 12, 20, 29, 40, 52, 68, 90)]
            for b in (12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 80, 112, 160)
        ],
        "P4 start grid",
    )
    path = ev.HERE / "torch-ext/gb10_qwen4_lowbit/microscale.py"
    module = ast.parse(path.read_text())
    code = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in module.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("FIT_LEVELS", "FIT_SHA256")
    }
    ev.check(
        digest
        == code["FIT_SHA256"]
        == check_grid([list(a) for a in code["FIT_LEVELS"]]),
        "Different installed codebook",
    )
    result = {
        key: combined(values, old)
        for key, values in (
            ("baseline", old),
            ("shared", shared),
            ("split", left | right),
        )
    }
    result["improved"] = sum(old[i][1] > shared[i][1] for i in old)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--refit", type=Path, metavar="CHECKPOINT")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    dst = a.folder / "fit.json"
    ev.check(
        not a.write or a.refit and not dst.exists(),
        "A fresh output and --refit are required",
    )
    data = run(a.refit) if a.refit else ev.read(dst)
    stats = audit(data)
    if a.write:
        a.folder.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    ev.check(data == ev.read(dst), "Fit did not reproduce")
    print(FIT, stats)


if __name__ == "__main__":
    main()
