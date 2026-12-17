"""Check the held-out prefix policy and four diagnostic vocabulary sizes offline."""

import argparse
import hashlib
import json
from pathlib import Path

import draft_horizon as h

import compact_mtp_check as check
import evidence as ev

PANEL = ev.OUT.parent
CASES = h.CASES
MODES = {"A": None, "B": 32768, "C": 8192, "D": 16384, "E": 65536}
ORDER = "ABCDEEDCBA"
DRIVER = "65216aec7ff9439f726fcc3976c082a73318ac49c14bbdc532b8856cd5a81299"
SOURCE = "16f24fb8dd676e4d1a6b181dee7b271c99603963"


def measure(d, profile, reference):
    ev.check(
        d["profile"] == profile
        and set(d["proof"]) == CASES.keys()
        and set(d["proof_events"]) == set(MODES)
        and d["layout"] == {m: check.layout(p) for m, p in MODES.items()},
        "Wrong experiment",
    )
    cache = 0
    for name, n in CASES.items():
        t = d["proof"][name]
        if name in ("short", "code"):
            ev.check(t == h.anonymize(reference[name]), "Changed fixed reference")
        ev.check(
            t["shape"] == [128, ev.V] and t["dtype"] == "torch.float32", "Bad logits"
        )
        for k in ("output_sha256", "raw_sha256", "scores_sha256"):
            ev.sha(t[k])
        cache += ev.cache_size(t["cache"], n + 127)
    order = [(i // len(MODES), p, m) for i, m in enumerate(ORDER) for p in CASES]
    ev.check(
        d["proof_digests"] == [ev.fingerprint(d["proof"][p]) for _, p, _ in order],
        "Changed target output or mismatched proof order",
    )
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
            h.coverage(seq, "A")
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
                "first_wall_tok_s": len(rows)
                * 64000
                / sum(r["total_ms"] for r in rows if r["rep"] == 0),
                "second_wall_tok_s": len(rows)
                * 64000
                / sum(r["total_ms"] for r in rows if r["rep"] == 1),
                "wall_tok_s": len(rows) * 128000 / sum(r["total_ms"] for r in rows),
                "decode_tok_s": len(rows) / sum(1 / r["decode_tok_s"] for r in rows),
            }
        summary[mode] = prompts
    return {"cache": cache, "prompt": summary}


def verify(d, panel):
    ev.check(
        ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        == d["verified"],
        "Record changed",
    )
    ev.check(
        d["driver"] == DRIVER
        and set(d["build"]) == {s.name for s in check.search_check.BUILDS}
        and all(
            b["kernel"]["commit"] == SOURCE and b["kernel"]["dirty"] is False
            for b in d["build"].values()
        ),
        "Wrong source",
    )
    folder = panel / "channel4/channel4"
    ev.check(d["cache"] == ev.read(folder / "target.json")["cache"], "Unexpected cache")
    return measure(d, "channel4", ev.read(folder / "classic.json")["traces"])


def run(a):
    driver = Path(__file__).with_name("compact_probe_run.py")
    ev.check(
        hashlib.sha256(driver.read_bytes()).hexdigest() == DRIVER, "Driver changed"
    )
    if a.private:
        d = h.strip_private(ev.read(a.private))
        d["verified"] = ev.fingerprint(d)
    else:
        d = ev.read(a.folder / "probe.json")
    result = verify(d, a.panel)
    if a.write:
        a.folder.mkdir(exist_ok=True, parents=True)
    for name, payload in (("probe", d), ("probe-summary", result)):
        raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        f = a.folder / (name + ".json")
        if a.write:
            f.write_text(raw)
        ev.check(raw == f.read_text(), "Stale " + name)
    print("Verified 60 complete traces and 60 timed generations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path)
    p.add_argument("--folder", type=Path, default=PANEL / "compact-mtp")
    p.add_argument("--panel", type=Path, default=PANEL)
    p.add_argument("--write", action="store_true")
    run(p.parse_args())
