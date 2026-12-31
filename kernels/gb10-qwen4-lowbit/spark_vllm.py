"""Append one published result without changing any earlier measurements."""

import argparse
import copy
import json
from pathlib import Path
from statistics import median

import spark_followup as prior
import spark_update as u
from spark_update import check, s

SHA = "553efb6311599680b8360e5da9fa9331cb9fd1b4"
INDEX = "81fcc40001742999d770a6ca64632056af038eafabed08dd4b35d41b368df182"
PIN = "0f6956b4f72e258ce0d693f8e7c2ef66879c7df7de5fb9130ae0aee3e48e792b"
DEST = s.DEST.with_name("spark-82")
NEW = "qwen4-35b-a3b-alssndr0-vllm-5f0f086"
PREV = NEW.removesuffix("-5f0f086")
OTHER = "qwen4-35b-a3b-theapathy-flux-v133"


def earlier(base):
    old = json.loads((prior.DEST / "sparkles.json").read_bytes())
    return prior.rebuild(old, prior.earlier(), base)


def expand(delta, previous):
    check(
        set(delta) == {"run", "reads"} and delta["run"]["id"] == NEW, "Wrong addition"
    )
    check(
        delta["run"]["selected"] is True and PREV not in previous["retired"],
        "Unexpected active entry",
    )
    d = copy.deepcopy(previous)
    d.update(commit=SHA, index=INDEX)
    d["retired"] = sorted([*previous["retired"], PREV])
    d["new"].append(delta["run"])
    d["new"].sort(key=lambda r: r["id"])
    d["reads"][NEW] = delta["reads"]
    return d


def compare(data, archive):
    rows = {r["id"]: r for r in data["runs"]}
    new, old, other = (rows[k] for k in (NEW, PREV, OTHER))
    check(
        new["package"] == old["package"] and new["tp"] == old["tp"] == 1,
        "Changed appliance",
    )
    check(
        new["comparison"] != old["comparison"] and old["selected"] is False,
        "Unexpected older comparison",
    )
    active = [r for r in rows.values() if s.primary(r)]
    check(new in active and other in active and old not in active, "Wrong selection")
    result = {}
    for k in s.N:

        def key(row, n=k):
            return median(row["concurrency"][n]["rates"])

        ranked = sorted(active, key=key, reverse=True)
        a, b = new["concurrency"][k], other["concurrency"][k]
        check(a["input_tokens"] == b["input_tokens"], "Different lengths")
        check(
            all(key(r) == r["concurrency"][k]["rate"] for r in ranked),
            "Published median differs",
        )
        result[k] = {
            "rank": ranked.index(new) + 1,
            "best": ranked[0]["id"],
            "best_rate": key(ranked[0]),
            "median": key(new),
            "other_median": key(other),
            "ttft": a["ttft"],
            "range": [min(a["rates"]), max(a["rates"])],
            "relative_pct": 100 * (key(new) / key(other) - 1),
            "same_input_lengths": len(a["input_tokens"]),
        }
    prompt = {}
    for length in u.LENGTHS:

        def speed(row, n=length):
            return archive["reads"][row["id"]][n]["cold"]["tokens_s"]

        visible = sorted(
            [r for r in active if r["cold"].get(length, {}).get("verified")],
            key=speed,
            reverse=True,
        )
        reading = archive["reads"][NEW][length]
        prompt[length] = {
            "visible": len(visible),
            "rank": visible.index(new) + 1,
            "rate": speed(new),
            "other_rate": speed(other),
            "cold_s": reading["cold"]["ttft_s"],
            "replay_s": reading["warm_replay"]["ttft_s"],
            "cached": reading["warm_replay"]["cached_tokens"],
        }
    return {
        "active": len(active),
        "concurrency": result,
        "prefill": prompt,
        "quality": {
            r["id"]: [name for i, name in enumerate(data["tasks"]) if i in r["passed"]]
            for r in (new, other)
        },
        "nll": {r["id"]: r["nll"] for r in (new, other)},
    }


def rebuild(delta, previous, base):
    d = expand(delta, previous)
    data = u.rebuild(
        d, base, sha=SHA, index=INDEX, extra=7, pairs=(138, 126), retired=2, cohort=18
    )
    check(s.digest(s.pack(d)) == PIN, "Changed submission or earlier reading")
    return data, d, compare(data, d)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo",
        type=Path,
        help="A bare SparkModelBench repository. Only read Git blobs.",
    )
    p.add_argument("--folder", type=Path, default=DEST)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and not a.repo:
        p.error("--write requires --repo")
    base = s.frozen()
    _, previous = earlier(base)
    path = a.folder / "alssndr0.json"
    if a.repo:
        complete = u.update(a.repo, base, sha=SHA, index=INDEX)
        check(s.digest(s.pack(complete)) == PIN, "Check the public run data")
        (row,) = [r for r in complete["new"] if r["id"] == NEW]
        delta = {"run": row, "reads": complete["reads"][NEW]}
    else:
        delta = json.loads(path.read_bytes())
    data, archive, summary = rebuild(delta, previous, base)
    for dest, raw in [
        (path, s.pack(delta)),
        (a.folder / "summary.json", s.pack(summary)),
        (a.folder / "compare.html", u.html(data, archive)),
    ]:
        if a.write:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        check(dest.read_bytes() == raw, "Archive differs: " + dest.name)
    print("Checked 82 submissions, 18 main entries and 138 cold/replay pairs")


if __name__ == "__main__":
    main()
