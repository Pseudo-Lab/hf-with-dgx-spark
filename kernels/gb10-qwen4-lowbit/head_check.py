"""CPU integrity checks for the GB10 output projection comparison."""

import argparse
import re
from pathlib import Path
from statistics import median

import evidence as ev
import summarize
import trace_check

REVISION = "d1a805abc49bd8863f36f85bacee389217047fb1"
PEER = {
    "csrc/exact_lm_head.cu": "b6129d3424b213dde7b2e2ce72730ca31a767a0ac78bc3520101592358e45ea0",
    "exact_lm_head/__init__.py": "ee0ea798958ca736ef90bbd26456b867a57b3cf42b79d2b015be2c55d367ecaa",
    "exact_lm_head/ops.py": "0b8eb1005c9b176fa20e149fc86be9123036d1a9b4a64d1ce3bb78cd1d55bd39",
    "exact_lm_head/ref.py": "3c3b02c9146b0da670987b2ea41f53ec816f5a6f645b2d50e3fbd1e995a6ba49",
}
SOURCES = {
    "head_inputs.py",
    "head_bench.py",
    "head_check.py",
    "accuracy.py",
    "quality.py",
    "benchmark_model.py",
    "experiment.py",
    "record.py",
    "study.py",
    "evidence.py",
    "summarize.py",
    "trace_check.py",
}
WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8)
ROUNDS = 12
STARTS = (0, 17, 41, 62, 88, 120, 128, 157, 183, 208, 231, 248)
DST = ev.OUT.parent / "head"


def integer(n, lo, hi):
    return type(n) is int and lo <= n <= hi


def validate(data, reference, *, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed record",
    )
    trace_check.environment(data, reference)
    ev.check(set(data["sources"]) == SOURCES, "Missing code fingerprints")
    for entry in ("kernel", "kernel-builder"):
        build = data["build"][entry]
        ev.check(
            build["dirty"] is False and re.fullmatch("[0-9a-f]{40}", build["commit"]),
            "Uncommitted build",
        )
    rev = data["build"]["kernel"]["commit"]
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            path = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(
                summarize.historical(rev, path) == digest, "Changed script " + name
            )
    traces = reference["traces"]
    ev.check(
        data["native_sha256"] == ev.fingerprint(traces)
        and data["native_logits"]
        == [traces[k]["raw_sha256"] for k in ("short", "code")],
        "Different native run",
    )
    ev.check(
        data["index_bytes"] == ev.V * (2048 * 5 // 8 + 16 * 4 + 8)
        and ev.finite(data["index_ms"])
        and data["index_ms"] > 0,
        "Unexpected index size or cost",
    )
    ev.check(data["peer"] in (None, REVISION), "Unknown peer")
    others = {"batched"}
    if data["peer"]:
        others.update(("block_max", "bound_int8"))
    ev.check(set(data["samples"]) == {"native", "rounding"}, "Missing stress test")
    for info in data["samples"].values():
        ev.sha(info["inputs"])
        ev.sha(info["scores"])
    for name in ("inputs", "scores"):
        ev.check(
            data["samples"]["native"][name] != data["samples"]["rounding"][name],
            "Duplicate stress test",
        )
    cases = data["records"]
    ev.check([d["width"] for d in cases] == list(WIDTHS), "Missing widths")
    result = {}
    for item in cases:
        for name in data["samples"]:
            run = item[name]
            ev.check(
                integer(run["tied_positions"], 0, 256)
                and (name == "native" or run["tied_positions"] > 0),
                "Invalid tie count",
            )
            ev.check(
                len(run["kept"]) == 256
                and all(integer(t, 1, ev.V) for t in run["kept"]),
                "Invalid candidate counts",
            )
            ev.check(
                run["logits_checked"] == 256 * ev.V and run["argmax_checks"] == 512,
                "Missing vocabulary or EOS checks",
            )
            ev.check(
                integer(run["peer_overflows"], 0, 256)
                and (data["peer"] or run["peer_overflows"] == 0),
                "Unknown overflow count",
            )
            ev.check(set(run["differences"]) == others, "Missing peer")
            for errors in run["differences"].values():
                ev.check(
                    set(errors) == {"id", "bf16_value"}
                    and all(integer(x, 0, 256) for x in errors.values()),
                    "Wrong mismatch count",
                )
            for field in ("kept", "tied_positions", "logits_checked", "argmax_checks"):
                ev.check(
                    run[field] == cases[0][name][field],
                    "Candidate set depends on batch width",
                )
        times = item["us"]
        ev.check(
            set(times) == others | {"serial", "lossless", "screen"}, "Missing timing"
        )
        ev.check(
            all(
                len(a) == ROUNDS and all(ev.finite(x) and x > 0 for x in a)
                for a in times.values()
            ),
            "Invalid timing rounds",
        )
        result[item["width"]] = {key: median(values) for key, values in times.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="?", default=DST / "screen.json")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    rows = validate(
        ev.read(args.input), ev.read(args.records / "reference.json"), git=args.git
    )
    for width, measurements in rows.items():
        print(width, {key: round(t, 1) for key, t in measurements.items()})
