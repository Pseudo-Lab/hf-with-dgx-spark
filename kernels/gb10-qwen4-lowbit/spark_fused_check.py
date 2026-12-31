"""Compare both GB10 loopback measurements with the exact same served tokens."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import spark_http_check as http


def clients(d):
    values = [v for x in d["runs"] if x["kind"] == "http" for v in x["clients"]]
    ev.check(len(values) == http.N, "Expected every served request")
    return values


def compare(base, fused):
    left, right = clients(base), clients(fused)
    for a, b in zip(left, right, strict=True):
        ev.check(
            all(
                a[k] == b[k]
                for k in ("input", "text", "output", "decoded", "usage", "finish")
            ),
            "Changed served text or IDs",
        )
    for k in ("cache", "traces", "settings", "transport"):
        ev.check(base[k] == fused[k], "Different cache, decoder, or client settings")
    ev.check(base["references"][0] == fused["references"][0], "Different workload")
    launch = [
        (a["chunks"][0], b["chunks"][0]) for a, b in zip(left, right, strict=True)
    ]
    elapsed = [(a["elapsed"], b["elapsed"]) for a, b in zip(left, right, strict=True)]

    def summary(pairs):
        a, b = zip(*pairs, strict=True)
        return {
            "ms": [median(a) / 1e6, median(b) / 1e6],
            "wins": sum(x > y for x, y in pairs),
            "count": len(pairs),
        }

    return {
        "first": summary(launch),
        "elapsed": summary(elapsed),
        "tokens": http.N * http.LIMIT,
    }


def verify(a):
    results = []
    rows = []
    for flag, path in ((False, a.previous), (True, a.folder)):
        d = ev.read(path / "result.json")
        args = argparse.Namespace(**(vars(a) | {"fused": flag}))
        summary = http.audit(d, http.inputs(args), a.git)
        ev.check(summary == ev.read(path / "summary.json"), "Incorrect loopback result")
        results.append(summary)
        rows.append(d)
    before, after = results
    checked = compare(*rows)
    ev.check(before["published"] == after["published"], "Different public reference")
    return checked | {
        "http_tps": [before["http_tps"], after["http_tps"]],
        "http_ratio": after["http_tps"] / before["http_tps"],
        "direct_ratio": after["direct_tps"] / before["direct_tps"],
        "remote_ratio": after["ratio"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    http.options(cli)
    cli.add_argument("folder", nargs="?", type=Path, default=http.FUSION)
    cli.add_argument("--previous", type=Path, default=http.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    report = verify(a)
    file = a.folder / "compare.json"
    if a.write:
        file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(file) == report, "Stale comparisons")
    print(report)
