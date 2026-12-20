"""Audit learned signs, held-out errors and CUDA Rust encoder targets."""

import argparse
import math
import re
from pathlib import Path

import adaptive_check as adaptive
import evidence as ev
import lane_fit_check as base
import summarize

OUT = ev.OUT.parent / "walsh-fit"
SOURCES = ("fit_lanes.rs", "fit_p4.rs", "lane_fit.py", "p4_fit.py", "walsh_fit.py")
STEPS = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96)
# Independent CPU dry run on four fixed panels. The last one never
# participates in fitting or early stopping. Hash the raw words separately.
PINS = {
    "same2": [
        "f34d095ce3be64344b8b5ed629e9bafc30ec8c556bab04ce7fcecd7717cab523",
        "00af8d87cefab2b182fa2793d9d25e43c90234c5d9b3ca947c07257316dfa440",
    ],
    "walsh2": [
        "219e924548de7e0d73344711c475211a6bf4654894858b2ef28d10de571b46bb",
        "551d3db0077273d064c753b4b6ec31ad24e13c4359769b876ae232fde26be033",
    ],
    "same3": [
        "207449894a44c7d5ba38c4412883f29c1dfc05310b9819c3debfa9f3f6710fc4",
        "3e02b8ec0af3b54094bc904e8532fa3a263f35661e25c56910be50037f455cf8",
    ],
    "walsh3": [
        "e98c341c558071fb0231a467024d3aa94ee083ceb3280da3c51e54e282a77d6d",
        "e57c61aac86cd77562ca0fc0df02d9b0dd448ad9a023ee4cebf728face0d992d",
    ],
}


def group(rows):
    energy, error, recovered = (math.fsum(r[i] for r in rows) for i in range(3))
    return {
        "energy": energy,
        "error": error,
        "relative": error / energy,
        "power": recovered / energy,
    }


def validate_one(k, item):
    bits = int(k[-1])
    rows = item["rows"]
    levels = item["levels"]
    loss = item["trace"]
    ev.check(
        set(item) == {"levels", "trace", "rows", "step", "words"}
        and len(levels) == 16
        and len(rows) == 80,
        "Missing panel or matrix",
    )
    for i in range(0, 16, 2):
        row = levels[i]
        vals = [base.as_float(v) for v in row]
        ev.check(
            len(row) == 1 << bits
            and vals == sorted(set(vals))
            and levels[i + 1] == [v ^ 32768 for v in row],
            "Expected exact mirror",
        )
    ev.check(
        len(loss) == len(STEPS)
        and all(
            type(step) is int and step == ref and 0 < a < 1 and 0 < b < 1
            for (step, a, b), ref in zip(loss, STEPS, strict=True)
        )
        and type(item["step"]) is int
        and item["step"] == min(loss, key=lambda line: line[2])[0],
        "Wrong screening step",
    )
    for i, (p, e, r, n, odd, reserved) in enumerate(rows):
        ev.check(
            p > 0
            and 0 < e < p
            and r > 0
            and n == adaptive.SIZES[i] // 8
            and 0 <= odd <= n
            and reserved == 0,
            "Bad matrix or lane count",
        )
    ev.check(
        [ev.fingerprint([rows, levels, loss]), item["words"]] == PINS[k],
        "Different CPU results",
    )
    return {
        name: group(part)
        for name, part in (("up", rows[::2]), ("down", rows[1::2]), ("all", rows))
    }


def audit(d, prior, *, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed fit",
    )
    base.audit(prior, git=git)
    ev.check(
        d["model"] == ev.REVISION
        and d["inputs"] == base.INPUTS
        and d["prior"] == ev.fingerprint(prior),
        "Wrong input or starting grid",
    )
    ev.check(
        set(d["source"]) == set(SOURCES)
        and re.fullmatch("[0-9a-f]{40}", d["revision"]),
        "Missing revision",
    )
    for name, digest in d["source"].items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(d["revision"], ev.HERE / name) == digest,
                "Source mismatch " + name,
            )
    sets = d["sets"]
    ev.check(sets.keys() == PINS.keys(), "Missing paired fit")
    stats = {k: validate_one(k, v) for k, v in sets.items()}
    result = {}
    for b in ("2", "3"):
        a = "same" + b
        c = "walsh" + b
        pairs = list(zip(sets[a]["rows"], sets[c]["rows"], strict=True))
        ev.check(all(x[0] == y[0] for x, y in pairs), "Different test weights")
        result[b] = {
            "baseline": stats[a],
            "walsh": stats[c],
            "won": sum(x[1] > y[1] for x, y in pairs),
            "delta": 1 - stats[c]["all"]["relative"] / stats[a]["all"]["relative"],
            "values": sum(r[3] for r, _ in pairs) * 8,
            "table_bytes": 256,
            "bits": int(b) + 0.5,
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=base.OUT / "result.json")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "fit.json"), ev.read(a.prior), git=a.git)
    ev.check(result == ev.read(a.folder / "summary.json"), "Summary mismatch")
    for b, record in result.items():
        print(b, record["won"], record["delta"])


if __name__ == "__main__":
    main()
