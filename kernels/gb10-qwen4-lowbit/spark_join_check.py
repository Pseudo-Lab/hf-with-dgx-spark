"""Compare ordinary fused decoding to joined prefill over the same local HTTP clients."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import spark_fused_check as prior
import spark_http_check as http


def arrivals(runs):
    rows = prior.clients(runs)

    def stats(values):
        return {
            "median_ms": median(values) / 1e6,
            "p95_ms": http.rank(values, 0.95) / 1e6,
        }

    first = [r["chunks"][0] for r in rows]
    second = [r["chunks"][1] for r in rows]
    gaps = [b - a for a, b in zip(first, second, strict=True)]
    return {
        "first": stats(first),
        "second": stats(second),
        "gap": stats(gaps),
        "over_second": sum(g > 10**9 for g in gaps),
        "groups": [
            stats([v for j, v in enumerate(first) if j % 32 // 8 == i])
            for i in range(4)
        ],
    }


def verify(a):
    short = getattr(a, "chunks", False)
    raw = []
    metrics = []
    for flag, folder in ((False, a.previous), (True, a.folder)):
        args = argparse.Namespace(
            **(
                vars(a)
                | {
                    "chunks": short and flag,
                    "joined": (not flag if short else flag),
                    "fused": not short and not flag,
                }
            )
        )
        data = ev.read(folder / "result.json")
        summary = http.audit(data, http.inputs(args), a.git)
        ev.check(summary == ev.read(folder / "summary.json"), "Stale transport metrics")
        metrics.append(summary)
        raw.append(data)
    a, b = metrics
    ev.check(
        a["published"] == b["published"]
        and (
            a["winner"] in http.JOINED
            and b["winner"] == http.CHUNKED[http.JOINED.index(a["winner"])]
            if short
            else a["winner"] == http.FUSED and b["winner"] in http.JOINED
        ),
        "Different workload or profile",
    )
    paired = prior.compare(*raw)
    if short:
        ev.check(
            raw[0]["references"] == raw[1]["references"],
            "Changed workload or QSA study",
        )
        paired["arrivals"] = [arrivals(d) for d in raw]
    return paired | {
        "path": b["winner"],
        "http_tps": [a["http_tps"], b["http_tps"]],
        "http_ratio": b["http_tps"] / a["http_tps"],
        "direct_ratio": b["direct_tps"] / a["direct_tps"],
        "remote_ratio": b["ratio"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    http.options(parser)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not args.folder:
        args.folder = http.CHUNK if args.chunks else http.JOIN
    if not args.previous:
        args.previous = http.JOIN if args.chunks else http.FUSION
    report = verify(args)
    path = args.folder / "compare.json"
    if args.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(report == ev.read(path), "Stale comparison")
    print(report)
