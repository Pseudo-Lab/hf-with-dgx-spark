"""Export temporary canonical words for the GB10 stripe decoder. Keep this directory private."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import evidence as ev
import matrix_grid_check as matrix
import stripe_grid
import stripe_grid_check as stripe


def sizes(i):
    ev.check(type(i) is int and 0 <= i < 80, "Invalid matrix number")
    return (256 << 20, 2048) if i % 2 == 0 else (128 << 20, 4096)


def digest(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify(folder, i, record, *, scheme="stripe"):
    ev.check(scheme in ("stripe", "dual"), "Unknown encoding")
    streams = sizes(i)
    for name, key, n in zip(
        ("words", "scales"),
        (record["candidates"][scheme]["words"], record["scales"]),
        streams,
        strict=True,
    ):
        p = folder / f"{i:02}.{name}"
        ev.check(
            not p.is_symlink()
            and p.is_file()
            and p.stat().st_size == n
            and digest(p) == key,
            "Not a verified stripe stream",
        )


def export(a):
    os.umask(0o077)
    if a.dual:
        import dual_grid
        import dual_kernel_check

        refs, _ = dual_kernel_check.inputs(a.inputs, True)
        scheme = "dual"
    else:
        refs, _ = stripe.verify(a.inputs / "stripe-grid", a.inputs, True)
        scheme = "stripe"
    control, _ = matrix.verify(a.inputs / "matrix-grid", a.inputs, True)
    keys = ev.read(a.root / "model.safetensors.index.json")["weight_map"]
    a.folder.mkdir(parents=True, exist_ok=False)
    size = sum(sum(sizes(i)) for i in range(80))
    ev.check(
        shutil.disk_usage(a.folder).free >= size + (2 << 30),
        "Need space for private words and scratch",
    )
    with tempfile.TemporaryDirectory(dir=a.folder) as tmp:
        exe = Path(tmp) / "encode"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / f"{scheme}_grid.rs", "-o", exe],
            check=True,
        )
        for i, row in enumerate(refs["rows"]):
            book = Path(tmp) / "grid.export"
            start = time.monotonic()
            args = (a.root, keys, exe, book, a.threads, i, control)
            if a.dual:
                fresh = dual_grid.measure(*args, refs)
            else:
                fresh, scales = stripe_grid.measure(*args)
                fresh["scales"] = hashlib.sha256(scales).hexdigest()
            ev.check(
                all(
                    fresh[k] == row[k]
                    for k in (
                        "input",
                        "energy",
                        "candidates",
                        "layer",
                        "side",
                        "scales",
                    )
                ),
                "Re-encoded word or loss changed",
            )
            for suffix in ("words", "scales"):
                book.with_suffix("." + suffix).rename(a.folder / f"{i:02}.{suffix}")
            verify(a.folder, i, row, scheme=scheme)
            print("verified", i, round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    p.add_argument(
        "--dual", action="store_true", help="Export the selected two-bank Walsh words"
    )
    export(p.parse_args())
