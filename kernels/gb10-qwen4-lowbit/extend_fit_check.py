"""Validate longer weight-only runs against the identical 96-step checkpoint."""

import argparse
import re
from pathlib import Path

import adaptive_check as adaptive
import evidence as ev
import lane_fit_check as base
import summarize
import walsh_fit_check as short

OUT = ev.OUT.parent / "extended-fit"
SOURCES = (*short.SOURCES, "extend_fit.py")
PINS = {
    "same1282": "4cf2fd49c4abded64ac42ff2239edfcc7a9ef5360e4a4b928d2ec3a5e0855306",
    "same1283": "28c33aca376f1af2f9c17f8acef4e0840b17464d8766c9f01c7a39bc29f049c4",
    "sign1282": "c02bf027eb9986fdcd8dbb0c0c8727c718babae57b02a6fb2c1891444ac49c40",
    "sign1283": "c82a099c6a84587d498e38586bd10b9d856e537fd155badc3147211e43db2b84",
    "walsh1282": "b9813cdac1741ee46d3d0be42d3d0cbae406bd03dd436ee8a4e8240518f343cc",
    "walsh1283": "1bcb26e29b759275b4114e39278275eb4837769d6674874d16459e54d545a0f4",
}


def contrast(x, y):
    pairs = list(zip(x, y, strict=True))
    ev.check(all(a[0] == b[0] for a, b in pairs), "Different weights")
    left, right = short.group(x), short.group(y)
    wins = sum(a[1] > b[1] for a, b in pairs)
    ties = sum(a[1] == b[1] for a, b in pairs)
    return {
        "initial": left,
        "extended": right,
        "change": right["relative"] / left["relative"] - 1,
        "lower": wins,
        "ties": ties,
        "higher": len(pairs) - wins - ties,
    }


def case(k, d, old):
    kind, stop = d["stop"]
    loss = d["trace"]
    ev.check(
        type(stop) is int
        and 96 <= stop <= 512
        and (kind == "fixed" or (kind == "limit" and stop == 512)),
        "Invalid stop",
    )
    schedule = sorted({*short.STEPS, *range(128, stop + 1, 32), stop})
    ev.check(loss[: len(short.STEPS)] == old["trace"], "Different training prefix")
    ev.check(
        len(loss) == len(schedule)
        and all(
            type(i) is int and i == j and 0 < a < 1 and 0 < b < 1
            for (i, a, b), j in zip(loss, schedule, strict=True)
        )
        and type(d["step"]) is int
        and d["step"] == min(loss, key=lambda row: row[2])[0],
        "Different screening rule",
    )
    levels = d["levels"]
    ev.check(len(levels) == 128, "Missing codebook")
    for left, right in zip(levels[::2], levels[1::2], strict=True):
        vals = [base.as_float(v) for v in left]
        ev.check(
            len(left) == 1 << int(k[-1])
            and vals == sorted(set(vals))
            and right == [v ^ 32768 for v in left],
            "Broken mirrors",
        )
    for name in ("prior", "third", "rows"):
        ev.check(len(d[name]) == 80, "Missing weight block")
        for i, (p, e, r, n, odd, reserved) in enumerate(d[name]):
            ev.check(
                p > 0
                and 0 < e < p
                and r > 0
                and n == adaptive.SIZES[i] // 8
                and 0 <= odd <= n
                and reserved == 0,
                "Invalid matrix",
            )
    ev.check(
        all(a[0] != b[0] for a, b in zip(d["third"], d["rows"], strict=True)),
        "Reused evaluation panel",
    )
    if d["step"] == old["step"]:
        ev.check(
            d["levels"] == old["levels"]
            and d["words"] == old["words"]
            and d["rows"] == old["rows"]
            and d["prior_words"] == d["third_words"]
            and d["prior"] == d["third"],
            "Changed fixed point",
        )
    result = {
        "stop": d["stop"],
        "step": d["step"],
        "third": contrast(d["prior"], d["third"]),
        "fourth": contrast(old["rows"], d["rows"]),
    }
    ev.check(ev.fingerprint(d) == PINS[k], "Different CPU record")
    return result


def audit(d, prior, anchor, *, git):
    short.audit(anchor, prior, git=git, expanded=True)
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed run",
    )
    ev.check(
        d["model"] == ev.REVISION
        and d["inputs"] == base.INPUTS
        and d["prior"] == ev.fingerprint(prior)
        and d["anchor"] == anchor["verified"],
        "Changed panels or reference",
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
                "Different source " + name,
            )
    ev.check(d["sets"].keys() == PINS.keys(), "Missing comparison")
    return {k: case(k, d["sets"][k], anchor["sets"][k]) for k in PINS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=base.OUT / "result.json")
    p.add_argument("--reference", type=Path, default=short.EXPANDED / "fit.json")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    stats = audit(
        ev.read(a.folder / "fit.json"),
        ev.read(a.prior),
        ev.read(a.reference),
        git=a.git,
    )
    ev.check(stats == ev.read(a.folder / "summary.json"), "Changed summary")
    for k, r in stats.items():
        print(
            k,
            r["stop"],
            r["step"],
            *[round(r[s]["change"] * 100, 6) for s in ("third", "fourth")],
        )
