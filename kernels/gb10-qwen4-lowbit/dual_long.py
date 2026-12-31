"""Continue the selected two-bank training, without changing the deployed weights."""

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import dual_grid
import dual_long_check as check
import evidence as ev
import lane_fit
import matrix_grid


def parse(text, work):
    traces = []
    end = fixed = winner = None
    for row in text.splitlines():
        words = row.split()
        if words[0] == "loss":
            ev.check(words[1] == check.NAME, "Changed bank")
            traces.append([int(words[2]), *map(float, words[3:])])
        elif words[0] == "stop":
            ev.check(end is None and words[2] in ("true", "false"), "Bad stop")
            end = int(words[1])
            fixed = words[2] == "true"
        else:
            ev.check(
                words[:2] == ["winner", check.NAME] and winner is None, "Bad selection"
            )
            winner = int(words[2])
            ev.check(float(words[3]) == min(v[3] for v in traces), "Changed score")
    raw = (work / (check.NAME + ".bin")).read_bytes()
    rows = [list(x) for x in struct.iter_unpack("<8H", raw[84:])]
    levels = [rows[i : i + 42] for i in range(0, len(rows), 42)]
    digests = {
        k: matrix_grid.filehash(work / (k + ".bin"))
        for k in ("prefix", "end", "next", check.NAME)
    }
    return {
        "levels": levels,
        "digests": digests,
        "step": winner,
        "end": end,
        "fixed": fixed,
        "trace": traces,
    }


def run(a):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ev.HERE).strip()

    ev.check(not git("status", "--porcelain"), "Use a clean checkout")
    control, base = check.inputs(a.inputs, True)
    d = {
        "model": ev.REVISION,
        "revision": git("rev-parse", "HEAD"),
        "parent": base["verified"],
        "source": {
            name: matrix_grid.filehash(ev.HERE / name) for name in check.SOURCES
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        files, raw = lane_fit.prepare(a.root, work)
        ev.check(raw["inputs"] == base["inputs"], "Different panels")
        start = work / "grid"
        start.write_bytes(
            b"".join(struct.pack("<4H", *v) for g in control["levels"] for v in g)
        )
        exe = work / "fit"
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
        # Only the two fit/selection panels are visible to this process.
        with (work / "log").open("w+") as output:
            subprocess.run(
                [exe, "extend", start, *files[:2], str(a.threads), work],
                stdout=output,
                check=True,
            )
            output.seek(0)
            d.update(parse(output.read(), work))
        check.selection(d, base)
        print("selected", d["step"], "last", d["end"], "fixed", d["fixed"], flush=True)
        d["scalar_groups"] = {}
        book = work / (check.NAME + ".bin")
        for split, src in zip(check.dual.single.SPLITS, files[2:], strict=True):
            d[split] = matrix_grid.replay(work, exe, book, src)
            d["scalar_groups"][split] = dual_grid.endpoints(
                {k: base[k] for k in ("sign", "bank")} | {"levels": d["levels"]},
                src,
                work / (book.stem + "-" + src.stem + ".words"),
            )
    d["verified"] = ev.fingerprint(d)
    result = check.audit(d, base, True)
    a.folder.mkdir(exist_ok=False, parents=True)
    for name, obj in (("fit", d), ("summary", result)):
        (a.folder / (name + ".json")).write_text(
            json.dumps(obj, allow_nan=False) + "\n"
        )
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=6)
    run(p.parse_args())
