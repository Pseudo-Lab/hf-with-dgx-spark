"""Compare two public snapshots while keeping all 80 earlier readings frozen."""

import argparse
import copy
import json
from pathlib import Path

import spark_update as u
from spark_update import check, s

SHA = "033f3dcb7e21161c78c01c9caf0c7f9f17b0bc9a"
INDEX = "5e2d84cb3f6b6baeb16bb9e96f31fc5d47fc1af32915c87940cf2b4793554f51"
PIN = "0be0a5f675d997340618f0a92494b7b9ee34d847e17538866223fe311e0dbe1b"
DEST = s.DEST.with_name("spark-81")
NEW = "qwen4-35b-a3b-sparkles-v360-dgx-spark-tp1"
PREV = NEW.replace("v360", "v340")


def earlier():
    raw = (u.DEST / "increment.json").read_bytes()
    check(s.digest(raw) == u.PIN, "Changed 80-run panel")
    return json.loads(raw)


def reduce_delta(d):
    # Only one run and its two latency lanes are new. Check all previous
    # rows against the earlier archive by reconstructing the full digest.
    (row,) = [r for r in d["new"] if r["id"] == NEW]
    return {"run": row, "reads": d["reads"][NEW]}


def expand(delta, prior):
    check(
        set(delta) == {"run", "reads"} and delta["run"]["id"] == NEW, "Wrong addition"
    )
    d = copy.deepcopy(prior)
    d.update(commit=SHA, index=INDEX)
    (old,) = [r for r in d["new"] if r["id"] == PREV]
    check(
        old["selected"] is True and delta["run"]["selected"] is True,
        "Wrong representative",
    )
    old["selected"] = False
    d["new"].append(delta["run"])
    d["new"].sort(key=lambda r: r["id"])
    d["reads"][NEW] = delta["reads"]
    return d


def rebuild(delta, prior, base):
    d = expand(delta, prior)
    data = u.rebuild(d, base, sha=SHA, index=INDEX, extra=6, pairs=(136, 124))
    check(s.digest(s.pack(d)) == PIN, "Changed run, lane or earlier submission")
    return data, d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo", type=Path, help="Read data from a bare SparkModelBench repository"
    )
    p.add_argument("--folder", type=Path, default=DEST)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and not a.repo:
        p.error("--write requires --repo")
    base = s.frozen()
    old = earlier()
    path = a.folder / "sparkles.json"
    if a.repo:
        d = u.update(a.repo, base, sha=SHA, index=INDEX)
        check(s.digest(s.pack(d)) == PIN, "Wrong public submission")
        delta = reduce_delta(d)
    else:
        delta = json.loads(path.read_bytes())
    data, complete = rebuild(delta, old, base)
    for dest, raw in [
        (path, s.pack(delta)),
        (a.folder / "compare.html", u.html(data, complete)),
    ]:
        if a.write:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        check(dest.read_bytes() == raw, "Archive differs: " + dest.name)
    print("Checked 81 submissions, 17 main entries and 136 cold/replay pairs")


if __name__ == "__main__":
    main()
