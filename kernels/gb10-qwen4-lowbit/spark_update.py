"""Refresh the public Qwen 4 sample and verify cold/replay timing boundaries."""

import argparse
import json
from pathlib import Path

import spark_panel
import spark_receipts as s

SHA = "a0ecc1c19817b3f444268a8fc01eaf3f0803851c"
INDEX = "f9cd25a01d424a72c91fdc86e484037ca576c1b73662d658783699edc9c534fb"
PIN = "7ebaf2357408ac6c2c54a438333d8175fa1e27c4fd96236783cd85f130920c20"
DEST = s.DEST.with_name("spark-update")
LENGTHS = ("8192", "32768")
URL = "https://github.com/Enntity/sparkmodelbench/tree/" + SHA
check = s.check


def verify_read(n, lanes, summary):
    """The dashboard alone cannot identify prompt reuse on all submissions."""
    for key in ("cold", "warm_replay"):
        t = lanes[key]
        check(
            s.positive(t["tokens_s"])
            and s.close(t["ttft_s"], int(n) / t["tokens_s"], 3),
            "Inconsistent first-token rate",
        )
        vals = t["cached_tokens"]
        check(
            type(vals) is list
            and len(vals) == 3
            and (
                vals == [None] * 3
                or all(type(x) is int and 0 <= x <= int(n) for x in vals)
            ),
            "Invalid reuse counts",
        )
    cold = lanes["cold"]
    check(
        cold["ttft_s"] == summary["ttft"]
        and summary["verified"] is (cold["cached_tokens"] == [0] * 3),
        "Invalid cold cache claim",
    )


def update(repo, old, *, sha=SHA, index=INDEX):
    data = s.extract(repo, sha=sha, index=index)
    prev = {r["id"]: r for r in old["runs"]}
    added = []
    changed = []
    times = {}
    for r in data["runs"]:
        uid = r["id"]
        raw = s.read(repo, "leaderboard/runs/" + uid + "/result.json", sha)
        check(s.digest(raw) == r["files"]["result"], "Unexpected result")
        lanes = json.loads(raw)["lanes"]["prefill"]
        times[uid] = {n: lanes[n] for n in LENGTHS if n in lanes}
        if uid not in prev:
            added.append(r)
        elif prev[uid] != r:
            check(
                prev[uid]["selected"] is True and r == prev[uid] | {"selected": False},
                "Existing result changed",
            )
            changed.append(uid)
    check(data["tasks"] == old["tasks"], "Quality tasks changed")
    return {k: v for k, v in data.items() if k not in ("runs", "tasks")} | {
        "base": s.FROZEN,
        "new": added,
        "retired": changed,
        "reads": times,
    }


def rebuild(
    d, old, *, sha=SHA, index=INDEX, extra=5, pairs=(134, 122), retired=1, cohort=17
):
    check(
        d["base"] == s.FROZEN
        and len(d["new"]) == extra
        and len(d["retired"]) == retired,
        "Wrong revision delta",
    )
    rows = [
        v | {"selected": False} if v["id"] in d["retired"] else v for v in old["runs"]
    ] + d["new"]
    data = {k: d[k] for k in ("commit", "index", "plan")} | {
        "tasks": old["tasks"],
        "runs": sorted(rows, key=lambda r: r["id"]),
    }
    s.validate(
        data, sha=sha, index=index, count=75 + extra, cohort=cohort, passed=(12, 14, 15)
    )
    check(
        [r["id"] for r in rows if s.gates(r) == 12]
        == ["qwen4-35b-a3b-sparkles-12bbc09-dgx-spark-tp1"],
        "Unexpected decode exceptions",
    )
    check(set(d["reads"]) == {r["id"] for r in rows}, "Missing cold results")
    count = verified = 0
    for row in rows:
        t = d["reads"][row["id"]]
        check(set(t) == set(row["cold"]) and set(t) <= set(LENGTHS), "Wrong lengths")
        for n, p in t.items():
            verify_read(n, p, row["cold"][n])
            count += 1
            verified += int(row["cold"][n]["verified"])
    check((count, verified) == pairs, "Unexpected prompt sample")
    return data


def html(data, d):
    view = []
    added = {r["id"] for r in d["new"]}
    for row in data["runs"]:
        uid = row["id"]
        view.append(
            {
                "id": uid,
                "name": spark_panel.label(row),
                "new": uid in added,
                "primary": s.primary(row),
                "vendor": row["vendor"],
                "selected": row["selected"],
                "precision": row["target"] + " / " + row["kv"],
                "tp": row["tp"],
                "tasks": len(row["passed"]),
                "gates": s.gates(row),
                "comparison": row["comparison"],
                "code": {
                    k: [v["rate"], v["ttft"]] for k, v in row["concurrency"].items()
                },
                "nll": row["nll"]["short"],
                "reads": {
                    k: [
                        v["cold"]["tokens_s"],
                        v["cold"]["ttft_s"],
                        row["cold"][k]["verified"],
                        v["warm_replay"]["ttft_s"],
                        v["warm_replay"]["cached_tokens"],
                    ]
                    for k, v in d["reads"][uid].items()
                },
            }
        )
    raw = json.dumps(
        view, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    check(
        all(
            template.count("@" + k + "@") == 1
            for k in ("URL", "DATA", "REV", "COUNT", "EXTRA")
        ),
        "Missing template slot",
    )
    revision = data["commit"]
    check(
        len(revision) == 40 and all(c in "0123456789abcdef" for c in revision),
        "Invalid revision",
    )
    return (
        template.replace("@URL@", URL.removesuffix(SHA) + revision)
        .replace("@REV@", revision[:8])
        .replace("@COUNT@", str(len(view)))
        .replace("@EXTRA@", str(len(added)))
        .replace("@DATA@", raw)
        .encode()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo",
        type=Path,
        help="Bare SparkModelBench repository for source verification",
    )
    p.add_argument("--folder", type=Path, default=DEST)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and not a.repo:
        p.error("--write requires --repo")
    old = s.frozen()
    path = a.folder / "increment.json"
    raw = s.pack(update(a.repo, old)) if a.repo else path.read_bytes()
    check(s.digest(raw) == PIN, "Changed public results")
    d = json.loads(raw)
    data = rebuild(d, old)
    for f, content in [(path, raw), (a.folder / "compare.html", html(data, d))]:
        if a.write:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(content)
        check(f.read_bytes() == content, "Different archive " + f.name)
    print("Checked 80 submissions, 17 main entries and 134 cold/replay pairs")


if __name__ == "__main__":
    main()
