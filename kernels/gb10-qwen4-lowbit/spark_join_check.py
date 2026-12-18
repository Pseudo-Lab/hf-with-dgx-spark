"""Compare ordinary fused decoding to joined prefill over the same local HTTP clients."""

import argparse
import json
from pathlib import Path

import evidence as ev
import spark_fused_check as prior
import spark_http_check as http


def verify(a):
    raw = []
    metrics = []
    for flag, folder in ((False, a.previous), (True, a.folder)):
        args = argparse.Namespace(**(vars(a) | {"joined": flag, "fused": not flag}))
        data = ev.read(folder / "result.json")
        summary = http.audit(data, http.inputs(args), a.git)
        ev.check(summary == ev.read(folder / "summary.json"), "Stale transport metrics")
        metrics.append(summary)
        raw.append(data)
    a, b = metrics
    ev.check(
        a["published"] == b["published"]
        and a["winner"] == http.FUSED
        and b["winner"] in http.JOINED,
        "Different workload or profile",
    )
    paired = prior.compare(*raw)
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
    parser.add_argument("folder", nargs="?", type=Path, default=http.JOIN)
    parser.add_argument("--previous", type=Path, default=http.FUSION)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = verify(args)
    path = args.folder / "compare.json"
    if args.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(report == ev.read(path), "Stale comparison")
    print(report)
