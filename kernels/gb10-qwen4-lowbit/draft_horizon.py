"""Audit a bounded, six-input proposal-extension study. Keep token lists private."""

import argparse
import hashlib
import json
from pathlib import Path

import evidence as ev

PANEL = ev.OUT.parent
SOURCE = "9bd3192a6cf8506424e69ef334c319bf556d90fb"
DRIVER = "7e6e5e99c653dca9b32068e9f421b1f0d045dfedf46e43b7294f9d6762207987"
CASES = {
    "short": 49,
    "code": 847,
    "code-c1r1n0": 61,
    "prose-c1r1n4": 59,
    "json-c1r1n8": 68,
    "reason-c1r1n10": 85,
}
PROFILES = {
    "reference": "lowbit/reference.json",
    "ring-mid": "parity-model/ring-mid.json",
}
ORDER = ("ABCCBA", "BCAACB")


def anonymize(t):
    v = dict(t)
    ids = v.pop("output")
    ev.tokens(ids, 128)
    ev.check(not set(ids).intersection(ev.EOS), "Unexpected EOS")
    v["output_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return v


def strip_private(d):
    d["proof"] = {k: anonymize(v) for k, v in d["proof"].items()}
    for row in d["measure"]:
        ev.check(
            row.pop("events") == d["proof_events"][row["mode"]][row["prompt"]],
            "Timed proposal path changed",
        )
    return d


def coverage(rows, mode):
    left = 127
    for drafted, checked, accepted in rows:
        ev.check(
            all(type(v) is int for v in (drafted, checked, accepted))
            and 0 <= accepted <= checked <= drafted < left
            and checked >= 1
            and (
                (drafted <= 7 and drafted - checked <= 1)
                or (mode != "A" and drafted == checked == 15)
            ),
            "Invalid draft or verification boundary",
        )
        left -= 1 + accepted
    ev.check(left in (0, 1), "Incomplete generation")


def measure(d, profile, reference):
    ev.check(
        d["profile"] == profile
        and set(d["proof"]) == CASES.keys()
        and set(d["proof_events"]) == set("ABC"),
        "Wrong experiment",
    )
    cache = 0
    for name, n in CASES.items():
        t = d["proof"][name]
        if name in ("short", "code"):
            ev.check(t == anonymize(reference[name]), "Changed fixed reference")
        ev.check(
            t["shape"] == [128, ev.V] and t["dtype"] == "torch.float32", "Bad logits"
        )
        for k in ("output_sha256", "raw_sha256", "scores_sha256"):
            ev.sha(t[k])
        cache += ev.cache_size(t["cache"], n + 127)
    order = [(rep, p, m) for rep, row in enumerate(ORDER) for p in CASES for m in row]
    for record, expected in zip(d["measure"], order, strict=True):
        ev.check(
            (record["rep"], record["prompt"], record["mode"]) == expected,
            "Order changed",
        )
        first, rate, wall = (record[k] for k in ("ttft_ms", "decode_tok_s", "total_ms"))
        ev.check(
            all(ev.finite(v) and v > 0 for v in (first, rate, wall))
            and first + 127000 / rate <= wall + 1e-5,
            "Bad timing",
        )
    summary = {}
    for mode, jobs in d["proof_events"].items():
        ev.check(jobs.keys() == CASES.keys(), "Different prompts")
        for seq in jobs.values():
            coverage(seq, mode)
        prompts = {}
        for name in (*CASES, "all"):
            events = [e for k, seq in jobs.items() if name in (k, "all") for e in seq]
            rows = [
                r
                for r in d["measure"]
                if r["mode"] == mode and name in (r["prompt"], "all")
            ]
            prompts[name] = {
                "rounds": len(events),
                "drafted": sum(e[0] for e in events),
                "checked": sum(e[1] for e in events),
                "accepted": sum(e[2] for e in events),
                "wide": sum(e[1] == 15 for e in events),
                "wide_hits": sum(e[2] for e in events if e[1] == 15),
                "wall_tok_s": len(rows) * 128000 / sum(r["total_ms"] for r in rows),
                "decode_tok_s": len(rows) / sum(1 / r["decode_tok_s"] for r in rows),
            }
        summary[mode] = prompts
    return {"cache": cache, "prompt": summary}


def verify(data, panel):
    ev.check(data["source"] == SOURCE and data["driver"] == DRIVER, "Wrong source")
    ev.check(
        ev.fingerprint({k: v for k, v in data.items() if k != "verified"})
        == data["verified"],
        "Record changed",
    )
    ev.check(data["profiles"].keys() == PROFILES.keys(), "Incomplete study")
    return {
        p: measure(data["profiles"][p], p, ev.read(panel / file)["traces"])
        for p, file in PROFILES.items()
    }


def run(a):
    script = Path(__file__).with_name("draft_horizon_run.py")
    ev.check(
        hashlib.sha256(script.read_bytes()).hexdigest() == DRIVER, "Driver changed"
    )
    if a.private:
        data = {
            "source": SOURCE,
            "driver": DRIVER,
            "profiles": {
                p: strip_private(ev.read(a.private / (p + ".json"))) for p in PROFILES
            },
        }
        data["verified"] = ev.fingerprint(data)
    else:
        data = ev.read(a.folder / "horizon.json")
    metrics = verify(data, a.panel)
    if a.write:
        a.folder.mkdir(exist_ok=True, parents=True)
    for file, v in (("horizon.json", data), ("summary.json", metrics)):
        raw = (json.dumps(v, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        p = a.folder / file
        if a.write:
            p.write_bytes(raw)
        ev.check(raw == p.read_bytes(), "Stale " + file)
    print("Verified 2 profiles, 36 exact traces and 144 timed generations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path)
    p.add_argument("--panel", type=Path, default=PANEL)
    p.add_argument("--folder", type=Path, default=PANEL / "draft-horizon")
    p.add_argument("--write", action="store_true")
    run(p.parse_args())
