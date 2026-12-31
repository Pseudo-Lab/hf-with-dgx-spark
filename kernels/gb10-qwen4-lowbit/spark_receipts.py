"""Audit published SparkModelBench Qwen4 measurements without running third-party code."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import median

SHA = "839c139320598b365c2b540d5b9be23ae1c181df"
RIG = "946394fa53db83a6865f6e3ae56594e1c299fb2a"
INDEX = "e4b7136f6ebd2df4cb780589a74e02fa6c1c21efa7ee6ec80ecfe4478ea2b41d"
PLAN = "93538adaee3c3f03f4031d0d6b176478f2ea9b410fe8c5a9b1b01fbd178bf4cc"
CORPUS = "123bf1032502b16d02e0c01ba0f8939c204de16c8a2fa1b87e1921aa439e7fa2"
PROMPTS = "0c3ac4015813af6a1b967659bd2289990fde895a5e43ae065b894d1e1f909ecb"
DEFAULT = "sparkmodelbench-v1"
MODEL = "Qwen4-35B-A3B"
URL = "https://github.com/Enntity/sparkmodelbench/tree/" + SHA
DEST = Path(__file__).resolve().parents[2] / "reports/qwen4-gb10/gb10-01/spark-panel"
KEY = "aggregate_end_to_end_tokens_per_second"
LABELS = ("code", "prose", "structured")
N = "1248"
SHORT, LONG = 24205, 31466
FROZEN = "2755813040e6e56acba58368a4b863ed8b84b692177050d90aa48f85ff6f629b"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def positive(x):
    return type(x) in (int, float) and 0 < x < 1e9 and math.isfinite(x)


def close(x, y, digits):
    return positive(x) and positive(y) and abs(x - y) <= 0.500001 * 10 ** (-digits)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(repo, filename, sha=SHA):
    """Read a tracked blob from a local bare repository, with no checkout."""
    return subprocess.check_output(
        [
            "git",
            "--no-replace-objects",
            "--git-dir",
            str(repo.resolve()),
            "cat-file",
            "blob",
            sha + ":" + filename,
        ]
    )


def asset(repo, name, want, sha=SHA):
    raw = read(repo, name, sha)
    check(digest(raw) == want, "Changed blob " + name)
    return json.loads(raw)


def pack(x):
    return (
        json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def raw_rounds(data, level, r):
    n = int(level)
    item = data[level]
    rounds = item["rounds"]
    check(
        len(rounds) == 3 and item[KEY]["median"] == r["aggregate_tokens_s"],
        "Incorrect round count or median",
    )
    wall = []
    rates = []
    inputs = []
    ttft = []
    dec = []
    for i, trial in enumerate(rounds, 1):
        streams = trial["streams"]
        times = trial["wall_seconds"]
        rate = trial[KEY]
        check(
            trial["round"] == i
            and len(streams) == n
            and positive(times)
            and positive(rate)
            and trial["completion_tokens"] == 256 * n,
            "Incomplete concurrency trial",
        )
        check(
            abs(rate - 256 * n / times) <= 0.000501 + rate * 0.000000501 / times,
            "Rounded wall time does not imply throughput",
        )
        wall.append(times)
        rates.append(rate)
        for y in streams:
            check(
                y["completion_tokens"] == 256
                and type(y["prompt_tokens"]) is int
                and y["prompt_tokens"] > 0,
                "Incomplete stream",
            )
            inputs.append(y["prompt_tokens"])
            ttft.append(y["ttft_seconds"])
            dec.append(y["decode_tokens_per_second"])
    check(
        median(rates) == r["aggregate_tokens_s"]
        and close(median(ttft), r["stream_ttft_s"], 3)
        and close(median(dec), r["stream_tokens_s"], 3),
        "Incorrect stream medians",
    )
    return {"wall": wall, "rates": rates, "input_tokens": inputs}


def workload(t, site):
    n = t["output_tokens"]
    gate = t["gate"]
    check(
        len(n) == 5
        and all(type(x) is int and 0 < x <= 8192 for x in n)
        and median(n) == site["output_tokens"]
        and close(t["tokens_s"], site["tokens_s"], 2),
        "Decode cap, median or rate changed",
    )
    check(
        gate["passed"] == site["gate_passed"]
        and 0 <= gate["passed"] <= gate["total"] == site["gate_total"] == 5,
        "Decode gates changed",
    )
    return {"rate": t["tokens_s"], "tokens": median(n), "passed": gate["passed"]}


def segment(data, summary, tag, count):
    t = data.get(tag)
    if summary.get(tag + "_nll") is None:
        check(t is None or not t.get("scored_tokens"), "Omitted NLL")
        return None
    check(
        t["non_finite"] == 0
        and t["scored_tokens"] == count == summary[tag + "_tokens"]
        and close(t["mean_nll"], summary[tag + "_nll"], 4),
        "Prompt scoring changed",
    )
    return t["mean_nll"]


def collect(repo, plan, x, *, sha=SHA):
    uid = x["id"]
    check(re.fullmatch(r"qwen4-35b-[a-z0-9._-]+", uid), "Unexpected run ID")
    root = "leaderboard/runs/" + uid
    hashes = {}

    def get(name):
        raw = read(repo, root + "/" + name + ".json", sha)
        hashes[name] = digest(raw)
        return json.loads(raw)

    entry = get("entry")
    d = get("result")
    for k in (
        "id",
        "date",
        "model_family",
        "engine_vendor",
        "tp_tier",
        "hardware_group",
        "precision",
        "checkpoint_use",
    ):
        check(entry[k] == x[k], f"{uid} entry {k} differs")
    check(
        d["protocol"] == plan
        and d["upstreams"]["rigmark"] == RIG
        and d["effort"] == x["effort"] == "low"
        and d["portable"] is x["portable"] is False
        and d["comparison_id"] == x["comparison_id"]
        and d["suite"].startswith(x["suite"]),
        "Changed protocol",
    )
    tp = {"tp1-128gb": 1, "tp2-256gb": 2}[x["tp_tier"]]
    check(x["hardware_group"] == f"{tp}× DGX Spark", "Unexpected hardware")
    l = d["lanes"]
    m = x["metrics"]
    decode = {tag: workload(l["decode"][tag], m["decode"][tag]) for tag in LABELS}
    check(
        sum(z["passed"] for z in decode.values()) == m["gates_passed"]
        and m["gates_total"] == 15,
        "Incorrect decode totals",
    )
    qt = plan["quality_tasks"]
    qual = l["quality"]
    check(
        set(qual) == set(qt) and all(type(y["passed"]) is bool for y in qual.values()),
        "Changed quality tasks",
    )
    passed = [i for i, k in enumerate(qt) if qual[k]["passed"]]
    q = m["quality"]
    check(
        len(passed) == q["raw_passed"] == q["passed"] and len(qt) == q["total"] == 12,
        "Quality score changed",
    )
    f = l["fidelity"]
    check(f["corpus_sha256"] == CORPUS, "Different corpus")
    nll = {
        k: segment(f, m["fidelity"], k, n)
        for k, n in [("short", SHORT), ("long_32k", LONG)]
    }
    files = (
        subprocess.check_output(
            [
                "git",
                "--no-replace-objects",
                "--git-dir",
                str(repo.resolve()),
                "ls-tree",
                "--name-only",
                sha + ":" + root,
            ]
        )
        .decode()
        .splitlines()
    )
    supplement = get("concurrency") if "concurrency.json" in files else None
    if "concurrency" not in l:
        check(
            supplement
            and supplement["protocol"] == plan
            and supplement["effort"] == "low"
            and supplement["comparison_id"] == d["comparison_id"]
            and supplement["trial"] != d["trial"]
            and supplement["upstreams"]["rigmark"] == RIG,
            "Unexpected separate concurrency run",
        )
        con = supplement["lanes"]["concurrency"]
        source = "separate"
    else:
        con = l["concurrency"]
        source = "rounds" if supplement else "summary"
    levels = {}
    for j in N:
        u = con[j]
        check(u["output_tokens"] == [256 * int(j)] * 3, "Short completion")
        check(
            all(
                close(u[k], m["concurrency"][j][k], 2)
                for k in ("aggregate_tokens_s", "stream_tokens_s", "stream_ttft_s")
            ),
            "Dashboard and receipt differ",
        )
        row = {
            "rate": u["aggregate_tokens_s"],
            "ttft": u["stream_ttft_s"],
            "stream": u["stream_tokens_s"],
        }
        if source == "rounds":
            row.update(raw_rounds(supplement, j, u))
        levels[j] = row
    cold = {}
    for length in ("8192", "32768"):
        if length in m["prefill"]:
            t = m["prefill"][length]
            cold[length] = {
                "ttft": t["cold_ttft_s"],
                "verified": t["cold_cache_verified"],
            }
    return {
        "id": uid,
        "files": hashes,
        "package": x["package"],
        "vendor": x["engine_vendor"],
        "date": x["date"],
        "tp": tp,
        "selected": x["is_current_best"],
        "suite": d["suite"],
        "comparison": x["comparison_id"],
        "target": x["precision"]["target"],
        "kv": x["precision"]["kv"],
        "checkpoint": x["checkpoint_use"],
        "decode": decode,
        "passed": passed,
        "nll": nll,
        "concurrency": levels,
        "source": source,
        "cold": cold,
    }


def extract(repo, *, sha=SHA, index=INDEX):
    site = asset(repo, "site/data/leaderboard.json", index, sha)
    plan = asset(repo, "protocol.json", PLAN, sha)
    rows = []
    for x in site["runs"]:
        if x["model_family"] == MODEL:
            try:
                rows.append(collect(repo, plan, x, sha=sha))
            except Exception as e:
                raise ValueError(x["id"]) from e
    return {
        "commit": sha,
        "index": index,
        "plan": PLAN,
        "tasks": plan["quality_tasks"],
        "runs": sorted(rows, key=lambda v: v["id"]),
    }


def gates(r):
    return sum(v["passed"] for v in r["decode"].values())


def primary(r):
    return (
        r["tp"] == 1
        and r["comparison"] == DEFAULT
        and r["selected"]
        and r["source"] == "rounds"
        and gates(r) == 15
    )


def validate(d, *, sha=SHA, index=INDEX, count=75, cohort=16, passed=(14, 15)):
    check(
        (d["commit"], d["index"], d["plan"]) == (sha, index, PLAN),
        "Different revisions",
    )
    rows = d["runs"]
    check(
        len(rows) == len({r["id"] for r in rows}) == count
        and len(set(d["tasks"])) == 12,
        "Unexpected cohort",
    )
    selected = set()
    for r in rows:
        key = r["tp"], r["package"]
        if r["selected"]:
            check(key not in selected, "Duplicate active submission")
            selected.add(key)
        check(
            len(r["passed"]) == len(set(r["passed"]))
            and set(r["passed"]) <= set(range(12)),
            "Unexpected task index",
        )
        check(
            set(r["decode"]) == set(LABELS) and gates(r) in passed,
            "Missing decode lane",
        )
        check(set(r["concurrency"]) == set(N), "Missing concurrency")
        for label, t in r["concurrency"].items():
            check(
                all(positive(t[k]) for k in ("ttft", "stream", "rate")), "Invalid speed"
            )
            if r["source"] != "rounds":
                check(
                    r["source"] in ("separate", "summary")
                    and set(t) == {"ttft", "stream", "rate"},
                    "Unexpected raw data",
                )
                continue
            n = int(label)
            check(
                len(t["wall"]) == len(t["rates"]) == 3
                and median(t["rates"]) == t["rate"]
                and len(t["input_tokens"]) == n * 3,
                "Missing trial or stream",
            )
            for elapsed, rate in zip(t["wall"], t["rates"], strict=True):
                check(
                    positive(elapsed)
                    and positive(rate)
                    and abs(elapsed * rate - 256 * n)
                    <= elapsed * 0.000501 + rate * 0.000000501,
                    "Inconsistent trial timing",
                )
    check(
        selected == {(r["tp"], r["package"]) for r in rows}, "Missing active submission"
    )
    check(sum(primary(r) for r in rows) == cohort, "Changed main cohort")


def frozen(folder=DEST):
    raw = (folder / "receipts.json").read_bytes()
    check(digest(raw) == FROZEN, "Changed SparkModelBench comparison")
    d = json.loads(raw)
    validate(d)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo",
        type=Path,
        help="Bare SparkModelBench repository, optional for offline checks",
    )
    p.add_argument("--folder", type=Path, default=DEST)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and a.repo is None:
        p.error("--write requires --repo")
    if a.repo is not None:
        raw = pack(extract(a.repo))
        check(digest(raw) == FROZEN, "Public source changed")
        if a.write:
            a.folder.mkdir(parents=True, exist_ok=True)
            (a.folder / "receipts.json").write_bytes(raw)
        check(
            (a.folder / "receipts.json").read_bytes() == raw,
            "Summary does not match source",
        )
    rows = frozen(a.folder)["runs"]
    count = sum(r["source"] == "rounds" for r in rows)
    print(
        "Qwen4",
        len(rows),
        "runs,",
        count * 12,
        "timed rounds,",
        count * 45,
        "streams,",
        sum(primary(r) for r in rows),
        "primary",
    )


if __name__ == "__main__":
    main()
