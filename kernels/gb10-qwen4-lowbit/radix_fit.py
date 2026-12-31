"""Fit a fixed radix for four- and five-digit packets of Qwen4 tags."""

import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adaptive_run
import evidence as ev
import lane_fit
import radix_check as check
import walsh_grid


def histogram(path, n):
    import numpy as np

    data = np.fromfile(path, dtype="<u4")
    tags = np.zeros(len(data), dtype=np.uint32)
    for j in range(7):
        tags |= (data >> (3 + 3 * j)) & (1 << j)
    ev.check(
        len(tags) == 819200 and max(tags) < n and not (data & 0xC4444444).any(),
        "Inactive tag or selector",
    )
    return np.bincount(tags, minlength=n).tolist()


def fit(root, inputs, folder):
    ref = check.reference(inputs, True)
    table = check.book(ref)
    folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        files, meta = lane_fit.prepare(root, work)
        data = walsh_grid.header(meta["inputs"], "bounded")
        data["source"] = {k: adaptive_run.file_hash(ev.HERE / k) for k in check.SOURCES}
        data["parent"] = ref["verified"]
        exe = work / "fit"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / "fit_lanes.rs", "-o", exe],
            check=True,
        )

        def one(n):
            trials = {}
            for method in check.SEEDS:
                prior = check.initialize(table, n, method)
                source = work / f"start{n}-{method}"
                walsh_grid.store(source, prior)
                text = adaptive_run.run_cmd(exe, "bounded", str(n), source, *files[:2])
                _, levels, _, trace = lane_fit.unpack(text)
                check.verify_active(levels, n)
                trials[method] = {
                    "start": ev.fingerprint(prior),
                    "levels": levels,
                    "trace": trace,
                }
            winner, step = check.select(trials)
            item = {"trials": trials, "winner": winner, "step": step}
            book = work / f"book{n}"
            walsh_grid.store(book, trials[winner]["levels"])
            for name, path in zip(("third", "last"), files[2:], strict=True):
                output = work / f"{name}-{n}"
                text = adaptive_run.run_cmd(exe, "replay", "2", book, path, output)
                item[name] = {
                    "rows": lane_fit.unpack(text)[0],
                    "words": adaptive_run.file_hash(output),
                    "tags": histogram(output, n),
                }
            print("selected", n, winner, step, flush=True)
            return str(n), item

        with ThreadPoolExecutor(max_workers=4) as pool:
            data["sets"] = dict(pool.map(one, check.ACTIVE))
        data["verified"] = ev.fingerprint(data)
        summary = check.verify(data, ref, True)
        walsh_grid.dump(folder, "fit", data)
        walsh_grid.dump(folder, "summary", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    a = p.parse_args()
    fit(a.root, a.inputs, a.folder)
