"""Train and test two four-level banks per signed pair without using any text."""

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import dual_grid_check as check
import evidence as ev
import lane_fit
import matrix_grid
import mix23_fit


def train(log, work, control):
    sets = {name: {"trace": []} for name in check.MODES}
    search = {"trace": []}
    changes = []
    for line in log.splitlines():
        kind, key, *values = line.split()
        if kind == "move":
            ev.check(int(key) == len(search["trace"]), "Out-of-order coordinate update")
            changes.append([*map(int, values[:3]), *map(float, values[3:])])
        elif kind == "step":
            ev.check(int(values[0]) == len(changes), "Wrong move count")
            search["trace"].append(
                {
                    "round": int(key),
                    "updates": changes,
                    "fit": float(values[1]),
                    "screen": float(values[2]),
                    "masks": json.loads(" ".join(values[3:])),
                }
            )
            changes = []
        elif kind == "winner" and key.isdigit():
            search["selected"] = int(key)
            ev.check(
                search["trace"][int(key)]["screen"] == float(values[0]), "Wrong loss"
            )
        elif kind == "loss":
            sets[key]["trace"].append([int(values[0]), *map(float, values[1:])])
        elif kind == "winner":
            row = sets[key]
            row["step"] = int(values[0])
            row["digest"] = matrix_grid.filehash(work / (key + ".bin"))
            ev.check(
                float(values[1]) == min(z[3] for z in row["trace"]),
                "Wrong selection loss",
            )
        else:
            raise ValueError("Unexpected search log")
    ev.check(not changes, "Incomplete search")
    masks = check.moves(search, control)
    winner = check.select(sets)
    chosen = {}
    for name in check.MODES:
        raw = (work / (name + ".bin")).read_bytes()
        sign, bank = check.banks(name, masks)
        ev.check(
            len(raw) == 84 + 80 * 42 * 16 and raw[:84] == bytes(sign + bank),
            "Wrong masks or grid",
        )
        levels = [list(a) for a in struct.iter_unpack("<8H", raw[84:])]
        grids = [levels[i : i + 42] for i in range(0, len(levels), 42)]
        ev.check(
            b"".join(check.levels(v) for v in grids) == raw[84:],
            "Wrong materialized levels",
        )
        if name == winner:
            chosen = {"sign": sign, "bank": bank, "levels": grids}
    return {"search": search, "sets": sets, "winner": winner, **chosen}


def scalar(xs, book, sign, bank):
    """Independent literal FP32 search over all 84 tags, in storage order."""
    from lane_order_check import rn

    best = float("inf")
    answer = None
    for tag in range(84):
        pair = tag // 2
        error = 0.0
        word = 0
        for j, x in enumerate(xs):
            neg = (tag & 1) ^ ((sign[pair] >> j) & 1)
            start = 4 * ((bank[pair] >> j) & 1)
            candidates = []
            for digit in range(4):
                y = check.stripe.bf16(book[pair][start + digit] ^ (neg << 15))
                delta = rn(x - y)
                candidates.append(rn(delta * delta))
            score = min(candidates)
            code = candidates.index(score)
            error = rn(error + score)
            word |= (code | (((tag >> j) & 1) << 3)) << (4 * j)
        if error < best:
            best = error
            answer = word
    return answer


def endpoints(data, src, packed):
    """Check every lane in the first and last 32-value block of all 80 matrices."""
    raw = src.read_bytes()
    words = packed.read_bytes()
    ev.check(len(raw) == 13107200 and len(words) == 3276800, "Incomplete sample")
    group = 0
    for i, grid in enumerate(data["levels"]):
        count = 4096 if i % 2 == 0 else 1024
        for b in (group, group + count - 1):
            block = struct.unpack_from("<32H", raw, 64 * b)
            for lane in range(4):
                xs = [
                    check.stripe.bf16(block[2 * lane + j % 2 + 8 * (j // 2)])
                    for j in range(8)
                ]
                answer = scalar(xs, grid, data["sign"], data["bank"])
                ev.check(
                    answer == struct.unpack_from("<I", words, 16 * b + 4 * lane)[0],
                    "Different sign, selector or level assignment",
                )
        group += count
    ev.check(64 * group == len(raw), "Different panel geometry")
    return 80 * 2 * 4


def measure(root, keys, exe, path, threads, i, prior, data):
    ev.check(path.suffix in (".bin", ".export"), "Choose a digest or export")
    path.write_bytes(check.table(data, i))
    path.with_suffix(".power").write_bytes(
        struct.pack("<d", check.stripe.power(prior, i))
    )
    row = mix23_fit.measure(
        root, keys, exe, path, threads, i // 2, i % 2, schemes=["dual"]
    )
    row["scales"] = matrix_grid.filehash(path.with_suffix(".scales"))
    return row


def run(a):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True, cwd=ev.HERE).strip()

    ev.check(not git("status", "--porcelain", "--", "."), "Use a clean checkout")
    refs = check.inputs(a.inputs, True)
    previous, striped, _ = refs
    d = {
        "revision": git("rev-parse", "HEAD"),
        "model": ev.REVISION,
        "inputs": previous["inputs"],
        "parents": [previous["verified"], striped["verified"]],
        "source": {k: matrix_grid.filehash(ev.HERE / k) for k in sorted(check.SOURCES)},
    }
    a.folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.folder) as tmp:
        work = Path(tmp)
        files, raw = lane_fit.prepare(a.root, work)
        ev.check(raw["inputs"] == d["inputs"], "Wrong sampling order")
        start = work / "grid"
        start.write_bytes(
            b"".join(struct.pack("<4H", *v) for g in previous["levels"] for v in g)
        )
        exe = work / "dual"
        subprocess.run(
            [
                "rustc",
                "-Dwarnings",
                "--edition=2021",
                "-O",
                "-C",
                "target-cpu=native",
                ev.HERE / "dual_grid.rs",
                "-o",
                exe,
            ],
            check=True,
        )
        # Do not pass either reporting panel to the trainer.
        log = subprocess.check_output(
            [exe, "train", start, *files[:2], str(a.threads), work], text=True
        )
        d.update(train(log, work, previous))
        print("selected", d["winner"], flush=True)
        for name, entry in d["sets"].items():
            for split, src in zip(check.single.SPLITS, files[2:], strict=True):
                entry[split] = matrix_grid.replay(
                    work, exe, work / (name + ".bin"), src
                )
        d["scalar_groups"] = {
            split: endpoints(d, src, work / (d["winner"] + "-" + src.stem + ".words"))
            for split, src in zip(check.single.SPLITS, files[2:], strict=True)
        }
        check.samples(d, previous)
        keys = ev.read(a.root / "model.safetensors.index.json")["weight_map"]
        d["rows"] = []
        for j in range(80):
            row = measure(
                a.root, keys, exe, work / "levels.bin", a.threads, j, previous, d
            )
            ev.check(
                row["input"] == striped["rows"][j]["input"]
                and row["scales"] == striped["rows"][j]["scales"],
                "Changed source or scale",
            )
            d["rows"].append(row)
            print("matrix", j, row["candidates"]["dual"]["words"][:12], flush=True)
    d["verified"] = ev.fingerprint(d)
    result = check.audit(d, refs, True)
    for k, obj in (("fit", d), ("summary", result)):
        with (a.folder / (k + ".json")).open("x") as f:
            json.dump(obj, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    print(result["full"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=6)
    run(p.parse_args())
