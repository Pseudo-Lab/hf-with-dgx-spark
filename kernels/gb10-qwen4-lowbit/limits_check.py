"""Audit all Qwen4 cache boundary runs with Python's standard library."""

import argparse
import json
from pathlib import Path

import evidence as ev

# Each tuple is (prefill, requested output). A generated token is fed back
# only if another prediction is needed. End at 2048 occupied cache slots.
CASES = (
    (2047, 2),
    (1, 17),
    (2, 5),
    (3, 5),
    (4, 9),
    (5, 10),
    (7, 9),
    (8, 9),
    (9, 9),
    (12, 7),
    (13, 7),
    (127, 6),
    (129, 6),
    (511, 6),
    (512, 6),
    (513, 6),
    (1023, 9),
    (1024, 9),
    (1025, 9),
    (2041, 8),
    (2042, 7),
    (2043, 6),
    (2044, 5),
    (2045, 4),
    (2046, 3),
    (2048, 1),
    (1, 2048),
    (2047, 2),
)


def audit(data, ref=None):
    rows = data["cases"]
    ev.check(data["verified"] == ev.fingerprint(rows), "Incomplete boundary run")
    ev.check(
        data["revision"] == ev.REVISION and data["gpu"] == "NVIDIA GB10",
        "Wrong model or GPU",
    )
    ev.check(
        [(r["prompt"], r["output"]) for r in rows] == list(CASES),
        "Wrong boundary inputs",
    )
    ev.check(rows[0] == rows[-1], "Previous request altered the result")
    if ref is not None:
        ev.check(data["rejected"] == 13, "Missing safety checks")
        ev.check(ref["cases"] == rows, "Boundary output mismatch")
        for name in (
            "model",
            "revision",
            "torch_git",
            "transformers",
            "driver",
            "cuda",
            "triton",
            "sm",
        ):
            ev.check(data[name] == ref[name], "Unexpected comparison environment")
    else:
        ev.check(data["profile"] == "reference", "HF reference missing")
    total = states = 0
    for r in rows:
        size, count = r["prompt"], r["output"]
        n = size + count - 1
        ev.check(1 <= n <= 2048, "Invalid cache position")
        ev.sha(r["prompt_sha256"])
        ev.sha(r["output_sha256"])
        for key in ("raw_sha256", "scores_sha256"):
            ev.check(len(r[key]) == (count + 127) // 128, "Missing logit slices")
            for value in r[key]:
                ev.sha(value)
        if count == 1:
            ev.check(r["state"] is None, "Unexpected decode state")
        else:
            states += ev.cache_size(r["state"], n)
        total += count
    return {
        "cases": len(rows),
        "tokens": total,
        "logits": ev.V * total,
        "cache_elements": states,
        "digest": data["verified"],
    }


def collect(folder):
    ref = ev.read(folder / "reference.json")
    result = {"reference": audit(ref)}
    for f in sorted(folder.glob("*.json")):
        if f.stem in ("reference", "summary"):
            continue
        item = ev.read(f)
        ev.check(item["profile"] == f.stem, "Mislabeled boundary record")
        result[f.stem] = audit(item, ref)
    ev.check(len(result) > 1, "No candidate")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=ev.OUT.parent / "boundary"
    )
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    stats = collect(a.folder)
    report = a.folder / "summary.json"
    if a.write:
        report.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(report) == stats, "Stale boundary report")
    for name, row in stats.items():
        print(name, row)
