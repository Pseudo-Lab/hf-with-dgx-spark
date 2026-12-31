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
EXPANDED = ev.OUT.parent / "sign128-fit"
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


EXPANDED_PINS = {
    "same1282": [
        "47d4afe2085dff486f1e0729686997194d7efb950e136014bb7f1432f0176e25",
        "9deea69f22f8cb1ac4eb3985b691ee40c7220fc9356b0455fc98a2d2b3df39cb",
    ],
    "same1283": [
        "89a98c92a950811f3e93e0cbe4b9533f649ae26e872e5bd5a1d328cba7999689",
        "af46a88518b4b934c51b17cc69a6d1501b39de20f38f5a0cdfaaa4842c204597",
    ],
    "sign1282": [
        "1acdc0d4a5fb52eaa914ad80bf64ba8e89b053c21b00da8abb2b8a4f06c0b862",
        "7659dd76737b754973b668edfe53ed35068ab4fb80d7241d99b3b4c8218bd3d5",
    ],
    "sign1283": [
        "841e818870533e3e0e2fb977c68f2986a6f4a6424917605abdac3f535c1d7b13",
        "aaaf7a76bda26c16ffa390ad32871bb8b7836889e21350ada726295f26b01717",
    ],
    "walsh1282": [
        "bdd906994e53df0d4fba35943a943bf071c6f3204ec5a2fc09929ed818d9d535",
        "82b57237ed1eb74955daad1822a4f89caa5131630f90e7109bea15131d117c74",
    ],
    "walsh1283": [
        "dd36e6da84094e74a48ff03a5687d284acdcfce1ec7a76c4e5e4c486e00ca6d6",
        "abe3655aec97bf5e3939ba36dfa224515f53177c4977f6339879fed80a5d7bad",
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
    expanded = k in EXPANDED_PINS
    pins = EXPANDED_PINS if expanded else PINS
    ev.check(k in pins, "Unknown sign pattern")
    count = 128 if expanded else 16
    bits = int(k[-1])
    rows = item["rows"]
    levels = item["levels"]
    loss = item["trace"]
    ev.check(
        set(item) == {"levels", "trace", "rows", "step", "words"}
        and len(levels) == count
        and len(rows) == 80,
        "Missing panel or matrix",
    )
    for i in range(0, count, 2):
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
        [ev.fingerprint([rows, levels, loss]), item["words"]] == pins[k],
        "Different CPU results",
    )
    return {
        name: group(part)
        for name, part in (("up", rows[::2]), ("down", rows[1::2]), ("all", rows))
    }


def audit(d, prior, *, git, expanded=False):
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
    pins = EXPANDED_PINS if expanded else PINS
    ev.check(sets.keys() == pins.keys(), "Missing paired fit")
    stats = {k: validate_one(k, v) for k, v in sets.items()}
    result = {}
    for b in ("2", "3"):
        suffix = ("128" if expanded else "") + b
        a = "same" + suffix
        c = ("sign" if expanded else "walsh") + suffix
        label = "sign128" if expanded else "walsh"
        pairs = list(zip(sets[a]["rows"], sets[c]["rows"], strict=True))
        ev.check(all(x[0] == y[0] for x, y in pairs), "Different test weights")
        result[b] = {
            "baseline": stats[a],
            label: stats[c],
            "won": sum(x[1] > y[1] for x, y in pairs),
            "delta": 1 - stats[c]["all"]["relative"] / stats[a]["all"]["relative"],
            "values": sum(r[3] for r, _ in pairs) * 8,
            "table_bytes": 2048 if expanded else 256,
            "bits": int(b) + (0.875 if expanded else 0.5),
        }
        if expanded:
            w = "walsh" + suffix
            control = list(zip(sets[w]["rows"], sets[c]["rows"], strict=True))
            ev.check(
                all(x[0] == y[0] for x, y in control), "Different comparison panel"
            )
            result[b].update(
                walsh128=stats[w],
                won_vs_walsh=sum(x[1] > y[1] for x, y in control),
                delta_vs_walsh=1
                - stats[c]["all"]["relative"] / stats[w]["all"]["relative"],
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--prior", type=Path, default=base.OUT / "result.json")
    p.add_argument("--git", action="store_true")
    p.add_argument("--expanded", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = EXPANDED if a.expanded else OUT
    result = audit(
        ev.read(a.folder / "fit.json"), ev.read(a.prior), git=a.git, expanded=a.expanded
    )
    ev.check(result == ev.read(a.folder / "summary.json"), "Summary mismatch")
    for b, record in result.items():
        print(b, record["won"], record["delta"])


if __name__ == "__main__":
    main()
