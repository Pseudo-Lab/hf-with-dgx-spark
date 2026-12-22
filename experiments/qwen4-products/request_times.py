"""Re-sum per-request clocks without importing the report generator.

The optional capture step uses directory birth times on the original GB10
filesystem. These bounds are an independent sanity check, not a benchmark
based on copied files. Git checkouts only need the exported intervals.
"""

import argparse
import csv
import io
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import tasks

ROOT = tasks.HERE.parents[1] / "reports/qwen4-gb10/gb10-01/products"
KEYS = (*tasks.ARMS, "hibana")
HEADERS = (
    "profile",
    "app",
    "turn",
    "input_tokens",
    "output_tokens",
    "model_ns",
    "tests_ns",
    "model_seconds",
    "tests_seconds",
    "file_window_ns",
    "passed",
    "checks",
    "source",
)


def ensure(value, label):
    if not value:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def nanos(value):
    """Keep the integer nanoseconds. Avoid summing rounded decimal strings."""
    ensure(type(value) is int and value > 0, "Invalid timestamp")
    sec, rem = divmod(value, 1_000_000_000)
    return f"{sec}.{rem:09}"


def file_window(folder):
    # run.py creates the turn directory directly before invoking an engine.
    # The response is decoded and then written before any browser tests run.
    # This window includes output handoff and cache hashing where applicable.
    # On Linux, st_ctime is metadata change time, not creation time.
    ts = subprocess.check_output(
        ["stat", "-c", "%w", str(folder)],
        text=True,
        env={"PATH": os.environ["PATH"], "LC_ALL": "C", "TZ": "UTC"},
    ).strip()
    prefix, dot, tail = ts.rpartition(".")
    ensure(
        dot and re.fullmatch(r"[0-9]{9} [+]0000", tail),
        "Need original filesystem birth time",
    )
    sec = int(datetime.strptime(prefix + " +0000", "%Y-%m-%d %H:%M:%S %z").timestamp())
    begin = sec * 1_000_000_000 + int(tail[:9])
    return (folder / "response.txt").stat().st_mtime_ns - begin


def rows(folder, arm, windows=None):
    base = folder / arm
    record = read(base / "run.json")
    values = []
    for entry in record["attempts"]:
        case, turn = entry["case"], entry["turn"]
        suffix = f"{arm}/{case}/r{turn}"
        home = folder / suffix
        src = home / "tokens.json"
        data = read(src)
        check = read(home / "browser/assessment.json")
        ensure(tasks.digest(src.read_bytes()) == entry["raw"], "Changed token data")
        ensure(data["case"] == case and data["turn"] == turn, "Mismatched task")
        elapsed = data["timing"]["total_ns"]
        tests = entry["test_ns"]
        window = file_window(home) if windows is None else windows[arm, case, turn]
        # Filesystem timestamps can have coarser resolution than steady clocks.
        ensure(
            type(window) is int and window > 0 and window + 50_000_000 >= elapsed,
            "Short wall interval",
        )
        ensure(tests >= check["eval_ns"], "Browser time undercounted")
        values.append(
            [
                arm,
                case,
                turn,
                len(data["input_ids"]),
                len(data["output_ids"]),
                elapsed,
                tests,
                nanos(elapsed),
                nanos(tests),
                window,
                sum(check["passed"].values()),
                len(check["passed"]),
                suffix + "/tokens.json",
            ]
        )
    return values


def csv_bytes(records):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADERS)
    writer.writerows(records)
    return buf.getvalue().encode()


def interval_series(folder, arm, trials, saved=None):
    """Milliseconds on a UI are display values. Reconstruct a separate I/O timeline."""
    trace = []
    zero = None
    previous = 0
    for i, r in enumerate(trials):
        path = (folder / r[-1]).parent
        metrics = read(path / "tokens.json")["timing"]
        if saved is None:
            answer = (path / "response.txt").stat().st_mtime_ns
            start = answer - r[9]
            report = (path / "browser/assessment.json").stat().st_mtime_ns
            if zero is None:
                zero = start
            a, b, c = (n - zero for n in (start, answer, report))
        else:
            mark = saved["turns"][i]
            a, b, c = map(
                mark.__getitem__, ("begin_ns", "response_ns", "assessment_ns")
            )
        ensure(
            all(type(t) is int for t in (a, b, c))
            and (a == 0 if i == 0 else a >= previous)
            and a < b <= c
            and b - a == r[9],
            "Bad independent timeline",
        )
        # test_ns includes process shutdown. The assessment file precedes it.
        ensure(c - b <= r[6] + 1_000_000_000, "Unexpected browser window")
        ts = (
            metrics.get("first_ns")
            if arm in ("native", "bf16", "channel4", "w3")
            else None
        )
        ensure(ts is None or type(ts) is int and 0 < ts <= r[5], "Invalid first token")
        trace.append(
            {
                "app": r[1],
                "turn": r[2],
                "begin_ns": a,
                "response_ns": b,
                "assessment_ns": c,
                "model_ns": r[5],
                "first_token_ns": ts,
                "test_ns": r[6],
            }
        )
        previous = c
    return {
        "file_interval_ns": previous,
        "generation_and_tests_ns": sum(r[5] + r[6] for r in trials),
        "turns": trace,
    }


def validate(folder, capture):
    out = folder / "requests.csv"
    report = read(folder / "summary.json")["arms"]
    if capture:
        ensure(not out.exists(), "Keep the original capture")
        windows = None
    else:
        with out.open(newline="") as file:
            windows = {
                (r["profile"], r["app"], int(r["turn"])): int(r["file_window_ns"])
                for r in csv.DictReader(file)
            }
    path = folder / "timeline.json"
    if capture:
        ensure(not path.exists(), "Keep original I/O timeline")
    saved = None if capture else read(path)
    series = {}
    logs = []
    for k in KEYS:
        trials = rows(folder, k, windows)
        series[k] = interval_series(folder, k, trials, None if capture else saved[k])
        d = report[k]
        total = d["totals"]
        ns = sum(r[5] for r in trials)
        checks = sum(r[6] for r in trials)
        observed = sum(r[9] for r in trials)
        ensure(
            (ns, checks, len(trials))
            == (total["ns"], total["browser_ns"], total["attempts"]),
            "Wrong arm total",
        )
        for c in tasks.CASES:
            group = [r for r in trials if r[1] == c]
            ensure(
                len(group) in (2, 3)
                and [r[2] for r in group] == list(range(1, len(group) + 1)),
                "Wrong order",
            )
            ensure(
                d["costs"][c]["ns"] == sum(r[5] for r in group)
                and d["costs"][c]["ns_with_tests"] == sum(r[5] + r[6] for r in group),
                "Wrong product total",
            )
            for r, t in zip(group, d["cases"][c], strict=True):
                ensure(
                    (t["ns"], t["test_ns"], t["tokens"], t["prompt"])
                    == (r[5], r[6], r[4], r[3]),
                    "Wrong request time",
                )
        print(
            k,
            len(trials),
            "attempts, model",
            nanos(ns),
            "s, with tests",
            nanos(ns + checks),
            "s, file windows",
            nanos(observed),
            "s",
        )
        logs.extend(trials)
    encoded = (json.dumps(series, indent=2, allow_nan=False) + "\n").encode()
    if capture:
        with path.open("xb") as f:
            f.write(encoded)
    ensure(path.read_bytes() == encoded, "Changed file timeline")
    raw = csv_bytes(logs)
    if capture:
        with out.open("xb") as file:
            file.write(raw)
    ensure(raw == out.read_bytes(), "Changed CSV or timestamps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    validate(a.folder, a.capture)
