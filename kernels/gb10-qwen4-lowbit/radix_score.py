"""Replay every expert assignment for four bounded sign tables with a CPU encoder."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import mix23_fit
import radix_score_check as check
import walsh_grid


def score(root, inputs, threads):
    folder = inputs / "radix-score"
    refs = check.references(inputs, True)
    base, _, prev, books = refs
    data = {
        "model": ev.REVISION,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ev.HERE, text=True
        ).strip(),
        "source": check.sources(),
        "anchors": [base["verified"], prev["verified"]],
        "books": ev.fingerprint(books),
        "rows": [],
    }
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    names = tuple(map(str, check.ACTIVE))
    folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        exe, book = Path(tmp) / "mix", Path(tmp) / "grids"
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--cfg",
                "radix",
                "-O",
                ev.HERE / "mix23_fit.rs",
                "-o",
                exe,
            ],
            check=True,
        )
        walsh_grid.store(
            book,
            [r for n in check.ACTIVE for r in books[str(n)][: ((n + 15) // 16) * 16]],
        )
        for i in range(40):
            for op in (0, 1):
                row = mix23_fit.measure(
                    root, shards, exe, book, threads, i, op, schemes=names
                )
                prior = base["rows"][2 * i + op]
                ev.check(
                    row["input"] == prior["input"] and row["energy"] == prior["energy"],
                    "Different source weights or energy",
                )
                data["rows"].append(row)
                print("scored", i, op, flush=True)
    data["verified"] = ev.fingerprint(data)
    result = check.audit(data, refs, True)
    walsh_grid.dump(folder, "fit", data)
    walsh_grid.dump(folder, "plan", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=8)
    args = p.parse_args()
    score(args.root, args.inputs, args.threads)
