"""Independently solve four groups in every stripe of both 3-bit formats.

Use NumPy on the CPU. Read the checkpoint and private files through
ordinary host buffers. Keep only counters and digests in the report.
"""

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import dual_sweep_check as check
import evidence as ev
import numpy as np


def fp(x):
    return (np.asarray(x, dtype="<u4") << 16).view("<f4")


def rounded(x):
    """Round an FP32 product to BF16 by inspecting the discarded half."""
    bits = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    hi, lo = bits >> 16, bits & 65535
    return hi + ((lo > 32768) | ((lo == 32768) & ((hi & 1) != 0)))


def solve(x, grid, scales):
    # x is [number of lanes,8]. Each lane owns a pair from each
    # eight-column slice of a K32 block. Build both signs explicitly.
    j = np.arange(8)
    tags = np.arange(84)
    walsh = np.array(
        [
            [1 - 2 * ((t & 1) ^ (((t // 2) & i).bit_count() % 2)) for i in range(8)]
            for t in range(84)
        ],
        dtype="<f4",
    )
    # Keep levels in [pair,bank,selector] order for each stripe.
    product = fp(grid)[None] * fp(scales.astype("<u4")[:, None, None, None] + 0x3F00)
    bank = fp(rounded(product))
    all_scores = []
    choices = []
    for i in j:
        y = bank[:, tags // 2, (i // 4) % bank.shape[2], :] * walsh[None, :, i, None]
        diff = x[:, None, i, None] - y
        costs = diff * diff
        # argmin returns the first selector, including exact ties.
        select = np.argmin(costs, axis=-1)
        choices.append(select)
        all_scores.append(
            np.take_along_axis(costs, select[:, :, None], axis=2)[:, :, 0]
        )
    score = all_scores[0].copy()
    for part in all_scores[1:]:
        score += part
    best = score.argmin(axis=1)
    q = np.arange(len(x))
    total = score[q, best]
    ties = (score == total[:, None]).sum(axis=1) > 1
    pair = [u + v for u, v in zip(all_scores[0::2], all_scores[1::2], strict=True)]
    tree = (pair[0] + pair[1]) + (pair[2] + pair[3])
    change = best != tree.argmin(axis=1)
    words = np.zeros(len(x), dtype="<u4")
    for i, choice in enumerate(choices):
        nibble = choice[q, best] + 8 * ((best >> i) & 1)
        words |= (nibble << (4 * i)).astype("<u4")
    return words, best, ties, change


def offsets(index, n, k):
    # Deterministically choose one of the 128*K/32 blocks in every
    # stripe without inspecting any values or their selected symbols.
    data = hashlib.shake_256(f"gb10/stripe/v1/{index}".encode()).digest(2 * n)
    return np.frombuffer(data, "<u2").astype(np.int64) % (4 * k)


def original(root, shards, index, side, m, k, selected, ref, power):
    key = f"model.language_model.layers.{index // 2}.mlp.experts.{side}"
    name = shards[key]
    ev.check(Path(name).name == name and name.endswith(".safetensors"), "Invalid shard")
    batch = 128 * k
    with (root / name).open("rb", buffering=0) as f:
        header = struct.unpack("<Q", f.read(8))[0]
        ev.check(0 < header < 16 * 1024**2, "Bad header")
        t = json.loads(f.read(header))[key]
        lo, hi = t["data_offsets"]
        ev.check(
            type(lo) is type(hi) is int
            and lo >= 0
            and hi - lo == 256 * m * k * 2
            and t["dtype"] == "BF16"
            and t["shape"] == [256, m, k],
            "Invalid expert",
        )
        f.seek(8 + header + lo)
        h = hashlib.sha256()
        samples = []
        factors = []
        for i in range(0, len(selected), 32):
            data = f.read(32 * batch * 2)
            h.update(data)
            raw = np.frombuffer(data, "<u2").reshape(32, -1, 32)
            samples.append(raw[np.arange(32), selected[i : i + 32]])
            y = fp(raw)
            # BF16 squares are exact in FP32 for these weights.
            energy = np.square(y).sum(axis=(1, 2), dtype="<f8")
            scales = rounded(np.sqrt((energy / batch) / power))
            ev.check(
                bool(((scales >= 0x3F00) & (scales < 0x4000)).all()),
                "Scale outside book",
            )
            factors.append((scales - 0x3F00).astype("u1"))
        ev.check(
            f.tell() == 8 + header + hi and h.hexdigest() == ref["input"],
            "Different weight tensor",
        )
    # [block,4 slices,4 lanes,pair] -> [group,8]
    x = (
        np.concatenate(samples)
        .reshape(-1, 4, 4, 2)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 8)
    )
    return fp(x), np.concatenate(factors)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def packet(folder, index, selected, k, ref, scheme, scales):
    stream = folder / f"{index:02}.words"
    h = hashlib.sha256()
    result = []
    with stream.open("rb") as f:
        for start in range(0, len(selected), 64):
            part = f.read(64 * 128 * k // 2)
            h.update(part)
            block = np.frombuffer(part, "<u4").reshape(64, 4 * k, 4)
            result.append(block[np.arange(64), selected[start : start + 64]])
        ev.check(
            not f.read(1) and h.hexdigest() == ref["candidates"][scheme]["words"],
            "Bad packed stream",
        )
    data = (folder / f"{index:02}.scales").read_bytes()
    ev.check(
        scales.tobytes() == data and digest(data) == ref["scales"], "Unmatched scale"
    )
    return np.concatenate(result).ravel()


def measure(a, shards, i, refs):
    control, old, new = refs
    side, m, k = [("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)][i % 2]
    picks = offsets(i, 256 * m // 128, k)
    prior = old["rows"][i]
    sample, scales = original(
        a.root, shards, i, side, m, k, picks, prior, control["scales"][i][0] / (64 * k)
    )
    out = {
        "matrix": i,
        "source": prior["input"],
        "scales": prior["scales"],
        "picks": digest(picks.astype("<u2").tobytes()),
        "sample": digest(sample.tobytes()),
    }
    grids = [control["levels"][i][::2], new["levels"][i]]
    records = {}
    tags = {}
    for label, folder, data, grid in zip(
        check.SCHEMES, (a.stripe, a.dual), (old, new), grids, strict=True
    ):
        ref = data["rows"][i]
        actual = packet(folder, i, picks, k, ref, label, scales)
        book = np.array(grid, dtype="<u2").reshape(42, -1, 4)
        results = [
            solve(sample[j : j + 512], book, scales[j // 4 : j // 4 + 128].repeat(4))
            for j in range(0, len(sample), 512)
        ]
        words, t, tie, change = (
            np.concatenate(parts) for parts in zip(*results, strict=True)
        )
        ev.check(np.array_equal(actual, words), "Wrong signed assignment")
        records[label] = actual
        tags[label] = t
        out[label] = {
            "input": ref["candidates"][label]["words"],
            "expected": digest(words.tobytes()),
            "actual": digest(actual.tobytes()),
            "groups": len(words),
            "ties": int(tie.sum()),
            "tree": int(change.sum()),
            "tree_ties": int((change & tie).sum()),
            "tags": np.bincount(t, minlength=84).tolist(),
        }
    out["word_changes"] = int((records["stripe"] != records["dual"]).sum())
    out["tag_changes"] = int((tags["stripe"] != tags["dual"]).sum())
    return out


def run(a):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ev.HERE, text=True).strip()

    ev.check(not git("status", "--porcelain"), "Use a clean checkout")
    refs = check.inputs(a.inputs, True)
    d = {
        "model": ev.REVISION,
        "revision": git("rev-parse", "HEAD"),
        "parents": [x["verified"] for x in refs],
        "numpy": np.__version__,
        "source": {
            name: digest((ev.HERE / name).read_bytes()) for name in check.SOURCES
        },
        "rows": [],
    }
    shards = ev.read(a.root / "model.safetensors.index.json")["weight_map"]
    for i in range(80):
        d["rows"].append(measure(a, shards, i, refs))
        print("verified", i, d["rows"][-1]["tag_changes"], flush=True)
    d["verified"] = ev.fingerprint(d)
    result = check.audit(d, refs, True)
    a.folder.mkdir(parents=True, exist_ok=False)
    for kind, obj in (("measure", d), ("summary", result)):
        (a.folder / (kind + ".json")).write_text(
            json.dumps(obj, allow_nan=False) + "\n"
        )
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "stripe", "dual", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    run(parser.parse_args())
