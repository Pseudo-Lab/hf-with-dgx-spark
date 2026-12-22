"""Audit four-way matched conversion costs and identical W2/W3 expert panels."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import survivor_check as base

OUT = ev.OUT.parent / "panel-fit"
SOURCES = base.SOURCES | {"panel_fit_run.py", "panel_fit_check.py"}
LAYERS = base.LAYERS
SHARDS = ()
ARMS = "ABCD"
# Each arm occupies each position and follows each other arm once within groups.
ORDER = "ABDCBCADCDBADACB"


def experiments():
    return (case for case in base.experiments() if case[0] != "ple")


def launches(mode, bits, arm):
    ev.check(
        mode in ("exp", "cyc") and bits in (2, 3) and arm in tuple(ARMS),
        "Unexpected trial",
    )
    counts = {}
    if arm in ("C", "D"):
        counts[f"survivor_{mode}{bits}"] = 8
    if arm in ("B", "D"):
        counts[f"panel_fit{bits}"] = 8
        counts[f"panel_rank{bits}"] = 4
    return counts


def paired(rows):
    out = {}
    for expected, row in zip(experiments(), rows, strict=True):
        mode, bits, layer, _, n = expected
        ev.check(row["sample"] == list(expected), "Unexpected matrix")
        ev.sha(row["source"])
        ev.sha(row["result"])
        for arm, sample in zip(ORDER, row["times"], strict=True):
            ev.check(
                sample["arm"] == arm
                and sample["result"] == row["result"]
                and type(sample["ns"]) is int
                and sample["ns"] > 0
                and sample["calls"] == launches(mode, bits, arm)
                and all(type(i) is int for i in sample["calls"].values()),
                "Different packed bytes, trial order or kernel counts",
            )
        times = {
            a: median(t["ns"] for t in row["times"] if t["arm"] == a) for a in ARMS
        }
        total = out.setdefault(
            f"{mode}{bits}",
            {
                "count": 0,
                "weights": 0,
                "ns": dict.fromkeys(ARMS, 0),
                "wins": dict.fromkeys(("AB", "AC", "AD", "CD", "BD"), 0),
                "layers": {},
            },
        )
        total["weights"] += n
        total["count"] += 1
        layer_times = total["layers"].setdefault(str(layer), dict.fromkeys(ARMS, 0))
        for k in ARMS:
            total["ns"][k] += times[k]
            layer_times[k] += times[k]
        for pair in total["wins"]:
            a, b = pair
            total["wins"][pair] += int(times[a] > times[b])
    for total in out.values():
        total["speedup"] = {
            a + b: total["ns"][a] / total["ns"][b] for a, b in total["wins"]
        }
        total["omit_layer_ad"] = [
            (total["ns"]["A"] - v["A"]) / (total["ns"]["D"] - v["D"])
            for v in total["layers"].values()
        ]
    return out


def same_samples(rows, reference):
    old = [s for s in reference["samples"] if s["sample"][0] != "ple"]
    for a, b in zip(rows, old, strict=True):
        for field in ("sample", "source", "result"):
            ev.check(
                a[field] == b[field],
                "Different " + field + " from the previous experiment",
            )


def model_launches(d, *, stages):
    # One cold, unsigned qualification packs 26 synthetic experts in
    # batches of eight in each direction. It performs two updates and
    # no ranking. prepare_ qualifies the fragment layout separately.
    # Only the first qualification is inside the timed loader.
    qualification = 2 * ((26 + 7) // 8) * 2
    n = d["calls"]["survivor_cyc3"]
    real = n - qualification
    expected = {"panel_fit3": n, "panel_rank3": real // 2}
    all_calls = {**expected, "panel_fit3": n + qualification}
    ev.check(
        type(n) is int
        and real > 0
        and real % 8 == 0
        and all(type(v) is int for v in d["panel_calls"].values())
        and d["panel_calls"] == all_calls,
        "Wrong signed fits or unsigned qualifications",
    )
    if stages:
        ev.check(
            d["panel_load"] == expected
            and d["panel_prepare"] == all_calls
            and all(
                type(v) is int
                for key in ("panel_load", "panel_prepare")
                for v in d[key].values()
            ),
            "Wrong launch phase",
        )
    else:
        ev.check(
            "panel_load" not in d and "panel_prepare" not in d and "samples" not in d,
            "Unexpected first-run fields",
        )


def first_model(d, root, git, reference):
    total = base.verify_model(d, root, git, sources=SOURCES, order=ORDER)
    model_launches(d, stages=False)
    ev.check(
        d["previous"] == reference["verified"]
        and d["calls"] == reference["calls"]
        and d["cache"] == reference["cache"]
        and d["traces"] == reference["traces"],
        "Unexpected first conversion",
    )
    return total


def compare(d, root, git):
    prior = ev.read(root / "survivor" / "result.json")
    first = base.compare(prior, root, git)
    total = base.verify_model(d, root, git, sources=SOURCES, order=ORDER)
    ev.check(
        d["previous"] == prior["verified"]
        and d["calls"] == prior["calls"]
        and d["cache"] == prior["cache"]
        and d["traces"] == prior["traces"],
        "Different baseline, applied search, or restored model",
    )
    model_launches(d, stages=True)
    total.update(
        panel_calls=d["panel_calls"],
        search_ns=first["total"]["candidate_ns"],
        search_speedup=first["total"]["candidate_ns"] / total["candidate_ns"],
        peak=d["peak"],
        search_peak=prior["peak"],
    )
    same_samples(d["samples"], prior)
    return {"total": total, "paired": paired(d["samples"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    summary = compare(ev.read(a.folder / "result.json"), a.inputs, a.git)
    summary["first"] = first_model(
        ev.read(a.folder / "initial.json"),
        a.inputs,
        a.git,
        ev.read(a.inputs / "survivor" / "result.json"),
    )
    output = json.dumps(summary, sort_keys=True, allow_nan=False, indent=2) + "\n"
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(output)
    ev.check(dst.read_bytes() == output.encode(), "Different panel summary")
    print(summary["total"])
