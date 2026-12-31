"""Audit the GC trace against the frozen BF16 request order, outputs and clocks."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import delta_scan_check as scan
import evidence as ev

OUT = scan.OUT.parent / "host-pause"
MODES = ("auto", "prime")
PROBE = Path(__file__).with_name("host_pause_run.py")
KEYS = tuple(scan.INPUTS)[:4]
FIELDS = {
    "faults",
    "minor",
    "user_us",
    "system_us",
    "VmSwap",
    "VmRSS",
    "RssAnon",
    "RssFile",
}


def timings(d):
    bounds = d["phases"]
    a, b, c, e = (bounds[k] for k in ("before", "after", "finish", "settled"))
    ev.check(
        0 < a < b < c < e and all(type(t) is int for t in bounds.values()),
        "Incorrect load boundaries",
    )
    calls = []
    prev = b
    for key in KEYS:
        for r in d["cases"][key]["runs"]:
            start = r["start"]
            ev.check(type(start) is int and start >= prev, "Reordered requests")
            prev = start + r["total_ns"]
            calls.append((start, start + r["first_ns"], prev, r["arm"], key))
    ev.check(prev <= c, "Incomplete final request")
    log = d["events"]
    pauses = []
    previous = 0
    for start, end in zip(log[::2], log[1::2], strict=True):
        low, high = start["at"], end["at"]
        ev.check(
            start["phase"] == "start"
            and end["phase"] == "stop"
            and previous < low < high,
            "Mismatched GC events",
        )
        previous = high
        for entry in (start, end):
            info = entry["counters"]
            ev.check(
                set(info) == FIELDS
                and all(type(v) is int and v >= 0 for v in info.values())
                and type(entry["at"]) is int
                and type(entry["collected"]) is int
                and entry["collected"] >= 0,
                "Bad resource counters",
            )
        change = {k: end["counters"][k] - start["counters"][k] for k in FIELDS}
        ev.check(
            all(change[k] >= 0 for k in ("faults", "minor", "user_us", "system_us")),
            "Counters decreased",
        )
        if high <= a:
            where = "load"
        elif a <= low < high <= b:
            where = "prime"
        elif c <= low < high <= e:
            where = "settle"
        elif b <= low < high <= c:
            where = "between"
        else:
            ev.check(low >= e, "Collection crossed a phase boundary")
            where = "teardown"
        x = {
            "region": where,
            "ns": high - low,
            "major": change["faults"],
            "minor": change["minor"],
            "swap_kib": [start["counters"]["VmSwap"], end["counters"]["VmSwap"]],
            "cpu_us": change["user_us"] + change["system_us"],
            "collected": end["collected"],
        }
        for j, (t0, t1, t2, arm, key) in enumerate(calls, 1):
            if low < t2 and t0 < high:
                ev.check(
                    where == "between" and t0 <= low < high <= t2,
                    "Collection crosses request boundary",
                )
                x.update(
                    region="generation",
                    request=j,
                    arm=arm,
                    tokens=int(key),
                    first_overlap_ns=max(0, min(t1, high) - low),
                )
        pauses.append(x)
    regions = [x["region"] for x in pauses]
    ev.check(
        regions.count("prime") == int(d["mode"] == "prime")
        and regions.count("settle") == 1,
        "Missing or extra explicit collection",
    )
    all_first = [v - u for u, v, *_ in calls]
    largest = max(all_first)
    i = all_first.index(largest)
    group = [
        v - u
        for u, v, _, arm, key in calls
        if key == calls[i][4] and arm == calls[i][3]
    ]
    return {
        "generation_ns": sum(w - u for u, _, w, _, _ in calls),
        "ttft_ns": sum(all_first),
        "worst_first_ns": largest,
        "worst_request": i + 1,
        "worst_group_median_ns": median(group),
        "request58_first_ns": all_first[57],
        "requests": len(calls),
        "load_ns": a,
        "prime_ns": b - a,
        "warmups_through_proofs_ns": c - b,
        "settle_ns": e - c,
        "end_to_end_ns": e,
        "after_load_ns": e - a,
        "collections": pauses,
    }


def audit(d, mode, ref):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Record changed",
    )
    ev.check(
        d["mode"] == mode
        and d["probe"] == hashlib.sha256(PROBE.read_bytes()).hexdigest()
        and list(d["cases"]) == list(KEYS)
        and all(d[k] == v for k, v in ref.items() if k not in ("cases", "verified")),
        "Changed build or instrumentation",
    )
    ev.check(
        len(d["limits"]) == 3 and all(type(x) is int and x > 0 for x in d["limits"]),
        "Inactive automatic GC",
    )
    for key, case in d["cases"].items():
        scan.trial(int(key), case["runs"])
        target = ref["cases"][key]
        ev.check(
            case["input"] == target["input"]
            and case["runs"][0]["proof"] == target["runs"][0]["proof"],
            "Changed input or output",
        )
    return timings(d)


def report(a):
    ref = ev.read(a.scan / "lossless-plus.json")
    scan.audit(ref, scan.COMMON.references(a, "lossless-plus"), "lossless-plus", a.git)
    limits = None
    results = {}
    for mode in MODES:
        d = ev.read(a.folder / (mode + ".json"))
        if limits is not None:
            ev.check(d["limits"] == limits, "Different GC thresholds")
        limits = d["limits"]
        results[mode] = audit(d, mode, ref)
        print(mode, results[mode]["requests"], results[mode]["worst_request"])
    file = a.folder / "summary.json"
    data = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(data)
    ev.check(file.read_text() == data, "Different GC totals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scan.COMMON.q.args(parser)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--scan", type=Path, default=scan.OUT)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    report(parser.parse_args())
