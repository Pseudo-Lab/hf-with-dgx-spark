"""Audit the route, memory, timing pairs and dense controls for the stripe decoder."""

import argparse
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import evidence as ev
import matrix_grid_check as matrix
import stripe_grid_check as stripe
import summarize
from evidence import check

OUT = ev.OUT.parent / "stripe-kernel"
PTX = "d4cf71579156cdf5c400a3d6ea56ab57c05ba58740ff3f452e73e46b8346796d"
DEVICE = "torch-ext/gb10_qwen4_lowbit/device.ptx"
SOURCES = stripe.SOURCES | {
    "stripe_grid_check.py",
    "stripe_export.py",
    "stripe_kernel_run.py",
    "stripe_kernel_check.py",
    "lane_model_run.py",
    "src/microscale.rs",
    "src/sign_words.rs",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + name + ".py"
        for name in (
            "lane_tables",
            "nested",
            "front",
            "checks",
            "parity",
            "signed_tables",
        )
    },
}
SEED = 45173
GEO = [(1024, 2048), (2048, 512)]
TRIALS = 9
REPEATS = 8
ORDER = ["plain", "unit", "stripe", "stripe", "unit", "plain"]
HITS = {
    "lane_jobs": 1,
    "gather_vectors": 2,
    **{
        f"stripe84{tail}_{name}": n
        for name in ("up", "down")
        for tail, n in (("", 1), ("_token", 32), ("_batch", 1), ("_vector", 2))
    },
}


@dataclass(frozen=True)
class Profile:
    scheme: str
    table_bytes: int
    ptx: str
    sources: set
    order: list
    hits: dict
    warps: dict | None = None


STANDARD = Profile("stripe", 2048, PTX, SOURCES, ORDER, HITS)


def inputs(folder, git):
    parent, _ = matrix.verify(folder / "matrix-grid", folder, git)
    source, _ = stripe.verify(folder / "stripe-grid", folder, git)
    return source, parent


def times(d, profile=STANDARD):
    order = profile.order
    outputs = d["output"]
    check(
        set(outputs) == set(order)
        and outputs[order[0]] == outputs[order[1]]
        and (profile.warps is None or len(set(outputs.values())) == 1),
        "A matched control changed the values",
    )
    for v in outputs.values():
        ev.sha(v)
    rows = d["us"]
    check(
        len(rows) == TRIALS
        and all(
            len(t) == len(order) and all(ev.finite(x) and x > 0 for x in t)
            for t in rows
        ),
        "Wrong timing order",
    )
    return {
        k: statistics.median((x[j] + x[-1 - j]) / 2 for x in rows)
        for j, k in enumerate(order[: len(order) // 2])
    }


def totals(pairs, profile=STANDARD):
    order = profile.order
    result = {k: sum(t[k] for t in pairs) for k in order[: len(order) // 2]}
    for k in order[1 : len(order) // 2]:
        result[k + "_wins"] = sum(t[k] < t[order[0]] for t in pairs)
        result[k + "_speed"] = result[order[0]] / result[k]
    return result


def row(data, expected, i, profile=STANDARD):
    m, k = GEO[i % 2]
    check(
        data["matrix"] == i
        and data["source"] == expected["input"]
        and data["words"] == expected["candidates"][profile.scheme]["words"]
        and data["scales"] == expected["scales"],
        "Different private input",
    )
    for key in ("table", "packed", "bf16"):
        ev.sha(data[key])
    lanes = 256 * m * k // 32
    size = (
        4 * (2 * lanes + 4 * ((lanes + 4) // 5)) + profile.table_bytes + 256 * m // 128
    )
    check(data["bytes"] == size, "Missed scale byte or packet tail")
    return size


def audit(d, refs, git, profile=STANDARD):
    check(
        d["model"] == ev.REVISION
        and d["ptx"] == profile.ptx
        and d["parent"] == refs["verified"]
        and d["seed"] == SEED
        and "GB10" in d["gpu"]
        and re.fullmatch("[0-9a-f]{40}", d["revision"])
        and d["order"] == profile.order
        and d["repeats"] == REPEATS,
        "Wrong model or launch",
    )
    check(
        d.get("warps") == profile.warps,
        "Changed block dimensions",
    )
    check(
        len(d["layers"]) == 40
        and type(d["peak"]) is int
        and d["peak"] > 0
        and set(d["source"]) == profile.sources
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Incomplete trace",
    )
    for name, value in d["source"].items():
        ev.sha(value)
        if git:
            check(
                summarize.historical(d["revision"], ev.HERE / name) == value,
                "Different source",
            )
    if git:
        check(
            summarize.historical(d["revision"], ev.HERE / DEVICE) == profile.ptx,
            "Different device code",
        )
    projections = []
    groups = {"1": [], "8": []}
    for layer in d["layers"]:
        ev.sha(layer["input"])
        check(
            len(layer["projections"]) == 2 and layer["calls"] == profile.hits,
            "Missing or extra launches",
        )
        projections.extend(layer["projections"])
        check(set(layer["trials"]) == set(groups), "Unexpected timing case")
        for k, arr in groups.items():
            arr.append(times(layer["trials"][k], profile))
    check(
        len({t["input"] for t in d["layers"]}) == 40
        and all(len({r[k] for r in projections}) == 80 for k in ("packed", "bf16")),
        "Repeated projections",
    )
    size = sum(
        row(a, b, i, profile)
        for i, (a, b) in enumerate(zip(projections, refs["rows"], strict=True))
    )
    return {
        "expert_bytes": size,
        "layers": 40,
        "experts": 256 * 40,
        "projections": len(projections) * 256,
        "weights": 40 * 256 * sum(m * k for m, k in GEO),
        "dense_values": 40 * 256 * sum(m for m, k in GEO),
        "calls": {k: v * 40 for k, v in profile.hits.items()},
        "sum_layer_medians_us": {k: totals(a, profile) for k, a in groups.items()},
    }


def verify(folder, root, git):
    raw = ev.read(folder / "measure.json")
    result = audit(raw, inputs(root, git)[0], git)
    check(result == ev.read(folder / "summary.json"), "Changed projection report")
    return raw, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git)[1])
