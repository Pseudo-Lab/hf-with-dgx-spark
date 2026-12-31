"""CPU weight experiment. Uses the checkpoint and a local ring-mid cache only."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import adaptive_check as check
import evidence as ev
import p4_fit


def run_cmd(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ring(path, source, *, split=2):
    """Read only the required W3 rows after verifying the complete cache."""
    import torch
    from gb10_qwen4_lowbit import tc_matrix
    from safetensors import safe_open

    ev.check(type(split) is int and split in (2, 3), "Unknown comparison panel")
    torch.set_num_threads(1)
    ev.check(file_hash(path) == check.W3, "Unexpected W3 checkpoint")
    ev.check(
        Path(tc_matrix.__file__).resolve() == check.SOURCES["tc_matrix.py"],
        "Use this checkout",
    )
    truth = torch.frombuffer(bytearray(source.read_bytes()), dtype=torch.bfloat16).view(
        40, -1
    )
    evidence = []
    with safe_open(path, framework="pt", device="cpu") as f:
        for i in range(40):
            for op, (key, m, k) in enumerate((("up", 1024, 2048), ("down", 2048, 512))):
                prefix = f"model.language_model.layers.{i}.mlp.experts.{key}."
                experts = torch.arange(64) * 4 + (3 * i + op + split) % 4
                rows = (
                    317 * experts + 71 * i + 127 * op + 211 * torch.arange(64) + 27
                ) % m
                rows = (rows + (rows % 128 == (29 * i + op * 13) % 128)) % m

                def get(name, *, e=experts, r=rows, p=prefix):
                    return f.get_tensor(p + name)[e, r].unsqueeze(1)

                w = SimpleNamespace(
                    shape=(64, 1, k),
                    bits=3,
                    cyclic=True,
                    low=get("low"),
                    high=get("high"),
                    scale=get("scale"),
                    bias=f.get_tensor(prefix + "bias"),
                    column=f.get_tensor(prefix + "column")[experts],
                )
                x = truth[i, : 64 * 2048] if op == 0 else truth[i, 64 * 2048 :]
                y = tc_matrix.reference(w).flatten()
                ev.check(
                    x.shape == y.shape and torch.isfinite(y).all().item(),
                    "Unexpected result",
                )
                xs, ys = x.double(), y.double()
                pair = torch.stack((xs.square(), (xs - ys).square(), ys.square())).sum(
                    1
                )
                evidence.append([*pair.tolist(), 0, 0, 0])
    return evidence


def parse(lines, d):
    for text in lines.splitlines():
        key, tag, ordinal, rest = text.split(maxsplit=3)
        if key == "grid":
            row = d["grids"].setdefault(tag, [])
            val = json.loads(rest)
        elif key == "screen":
            ev.check(
                int(ordinal) == check.STEPS[len(d["screen"].get(tag, []))],
                "Unexpected step",
            )
            d["screen"].setdefault(tag, []).append(
                [int(ordinal), *map(float, rest.split())]
            )
            continue
        else:
            ev.check(key == "row", "Unexpected record")
            row = d["rows"].setdefault(tag, [])
            terms = rest.split()
            val = [*map(float, terms[:3]), *map(int, terms[3:])]
        ev.check(int(ordinal) == len(row), "Missing matrix or scale")
        row.append(val)


def prepare(tmp, root):
    paths = [tmp / name for name in ("fit.bin", "screen.bin", "final.bin")]
    samples = p4_fit.sample(root, paths[:2], additional=paths[2])
    hashes = [file_hash(p) for p in paths]
    ev.check(hashes == check.INPUTS, "Unexpected weight rows")
    return {"inputs": hashes, "samples": samples}


def study(root, cache, folder):
    revision = run_cmd("git", "-C", ev.HERE, "rev-parse", "HEAD")
    ev.check(
        not run_cmd("git", "-C", ev.HERE, "status", "--porcelain", "--", "."),
        "Dirty source",
    )
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        d = prepare(tmp, root)
        args = ["rustc", "--edition=2021", "-O", ev.HERE / "adaptive_blocks.rs"]
        subprocess.run([*args, "--test", "-o", tmp / "unit"], check=True)
        subprocess.run([tmp / "unit"], check=True)
        subprocess.run([*args, "-o", tmp / "blocks"], check=True)
        d.update(
            revision=revision,
            source={k: file_hash(v) for k, v in check.SOURCES.items()},
            platform=platform.machine(),
            compiler=run_cmd("rustc", "-V"),
            model=ev.REVISION,
            cache=check.W3,
            rows={},
            grids={},
            screen={},
            streams={},
        )
        streams = tmp / "streams"
        streams.mkdir()
        for mode in ("blocks", *map(str, range(9))):
            print("Measuring", mode, flush=True)
            parse(
                run_cmd(
                    tmp / "blocks",
                    tmp / "fit.bin",
                    tmp / "screen.bin",
                    tmp / "final.bin",
                    streams,
                    mode,
                ),
                d,
            )
        for path in sorted(streams.iterdir()):
            d["streams"][path.name] = [path.stat().st_size, file_hash(path)]
        d["rows"]["ring"] = ring(cache, tmp / "final.bin")
        d["verified"] = ev.fingerprint(d)
    summary = check.audit(d, git=True)
    for name, data in (("result", d), ("summary", summary)):
        (folder / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print("Verified", summary["values"], "weights")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "folder"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    os.umask(0o077)
    a.folder.mkdir(parents=True, exist_ok=False)
    study(a.root, a.cache, a.folder)


if __name__ == "__main__":
    main()
