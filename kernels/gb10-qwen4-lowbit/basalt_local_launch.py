"""Run only one Qwen4 process at a time. Always dispose of the temporary BF16 rows."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import basalt_local_check as check
import evidence as ev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "public", "folder", "scratch"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    for fold in check.FOLDS:
        if all(check.filename(a.folder, k, fold).is_file() for k in check.PROFILES):
            continue
        with tempfile.TemporaryDirectory(dir=a.scratch, prefix="local-") as tmp:
            for k in check.PROFILES:
                fields = Path("/proc/meminfo").read_text().splitlines()
                available = next(
                    int(s.split()[1]) for s in fields if s.startswith("MemAvailable:")
                )
                ev.check(available > 98_000_000, "Insufficient free unified memory")
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        ev.HERE / "basalt_local_run.py",
                        a.root,
                        a.private,
                        a.inputs,
                        a.public,
                        a.folder,
                        tmp,
                        k,
                        str(fold),
                    ],
                    check=True,
                )
    subprocess.run(
        [
            sys.executable,
            "-BES",
            ev.HERE / "basalt_local_check.py",
            a.folder,
            "--inputs",
            a.inputs,
            "--git",
            "--write",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
