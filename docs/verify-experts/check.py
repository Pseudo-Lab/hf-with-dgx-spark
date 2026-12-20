"""Verify all four profiled generations and recompute the time spent building wide jobs."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent))
import check_hf_wide as w

ev = w.ev
OUT = ev.OUT.parent / "hf-job-share"
KERNEL = "850dee097bbd575f160d0687a4bb4b54e196a04f"
DRIVER = "9cdfa44dd6e8483d58de1141f37f5d71d10b5d267f5d10ed26c909b9a8b08d44"
PINS = {
    "w3-shared-jobs": "e46c8d90c8dff8390f94c9bf0a29e0fdbfd0fd92765f23452b13c112314284dd",
    "bf16-wide": "762600dbfb40805067b43b6b0d38123d1219f4b3cbd8dd16fe8ca97cf094f4db",
    "bf16-jobs": "029ab0c96e8ac54ac545e1a64a7eb89f9d6fee3d971fd7fda2e66c86e991eaf8",
    "w3-shared-wide": "e31792397a0dfc53c2e64aeab6f78a9b353062c6d321ccbf21b51edfc4b66b2f",
}
SOURCES = w.SOURCES | {
    "kernel_time.py",
    "src/ranked_routes.rs",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + k + ".py"
        for k in ("moe", "front", "ranked_routes")
    },
}
EXPECTED = {"bf16": {512: 40, 1024: 280}, "w3-shared": {1024: 280}}
PROJECTIONS = {
    "bf16": ("bf16_in128", "bf16_out128"),
    "w3-shared": (
        "panel_i8_quad_2048_128",
        "panel_i8_quad_4096_128",
        "panel_i8_query_2048_128",
    ),
}


def breakdown(mode, arm, p):
    times = p["by_name"]
    ev.check(
        all(
            re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,94}", name)
            and type(n) is int
            and n > 0
            and type(t) is int
            and t >= 0
            for name, (n, t) in times.items()
        ),
        "Bad event",
    )
    ev.check(
        type(p["calls"]) is int
        and p["calls"] == sum(n for n, _ in times.values())
        and type(p["kernel_ns"]) is int
        and p["kernel_ns"] == sum(t for _, t in times.values()) > 0,
        "Bad sums",
    )
    widths = EXPECTED[mode]
    rank = {f"rank_jobs_{n}": v for n, v in widths.items()}
    name = "gather_tiles" if mode == "bf16" else "gather_tile_vectors"
    expected = (
        {name: sum(widths.values()), "compact_wide": sum(widths.values())}
        if arm == "wide"
        else rank
    )
    observed = {
        k: v[0]
        for k, v in times.items()
        if k in ("compact_wide", "gather_tile_vectors", "gather_tiles")
        or k.startswith(("rank_jobs_", "expert_jobs_", "broad_jobs_"))
    }
    ev.check(observed == expected, "Wrong number of schedule launches")
    if arm == "wide":
        ev.check(p["grid_x"].keys() == {name}, "Unexpected gather")
        rows = p["grid_x"][name]
        ev.check(
            {g: a for g, (a, b) in rows.items()}
            == {str(k * 8): n for k, n in widths.items()}
            and all(type(b) is int and b > 0 for a, b in rows.values())
            and sum(b for a, b in rows.values()) == times[name][1],
            "Wrong grid",
        )
    else:
        ev.check(not p["grid_x"], "Unexpected gather")
    route = sum(times[k][1] for k in expected)
    projection = sum(times[k][1] for k in PROJECTIONS[mode])
    ev.check(0 < route + projection <= p["kernel_ns"], "Incorrect components")
    return {
        "schedule_ns": route,
        "share": route / p["kernel_ns"],
        "schedule_calls": sum(expected.values()),
        "projections_ns": projection,
        "projection_share": projection / p["kernel_ns"],
        "kernel_ns": p["kernel_ns"],
        "calls": p["calls"],
    }


def audit(inputs, git):
    ev.check(
        hashlib.sha256((HOME / "profile_jobs.py").read_bytes()).hexdigest() == DRIVER,
        "Different capture script",
    )
    out = {}
    for mode, widths in EXPECTED.items():
        anchor = w.anchor(inputs, mode)
        proof = anchor["proof"]["struct"]
        wide = ev.read(inputs / "hf-wide" / w.filename(mode, 1))
        w.audit(wide, inputs, mode, 1, git)
        ev.check(
            wide["arm"] == "wide" and wide["proof"]["struct"] == proof,
            "Different control",
        )
        pair = out[mode] = {}
        for arm in ("wide", "jobs"):
            k = mode + "-" + arm
            d = ev.read(inputs / "hf-job-share" / (k + ".json"))
            w.retrieval_check.provenance(
                d, anchor, SOURCES, git, builds=w.search_check.BUILDS
            )
            ev.check(
                d["mode"] == mode
                and d["arm"] == arm
                and d["source"] == anchor.get("source")
                and d["fixtures"] == anchor["fixtures"]
                and d["anchor"] == anchor["verified"]
                and d["command"] == w.command(mode, arm) + ["--fast-preflight"],
                "Different inputs",
            )
            ev.check(
                d["driver_sha256"] == DRIVER
                and all(b["kernel"]["commit"] == KERNEL for b in d["build"].values()),
                "Changed build",
            )
            ev.check(
                0 < d["peak"] <= d["reserved"] < 100 * 2**30
                and d["route"] == wide["paths"]["struct"]
                and d["route"]["cycles1024"] == 7
                and d["route"]["periodic_blocks"] * 40 == sum(widths.values()),
                "Changed route",
            )
            ev.check(
                d["tokens"] == proof["tokens"]
                and d["output"] == proof["output"]
                and d["cache"] == ev.fingerprint(proof["cache"]),
                "Changed tokens or cache",
            )
            pair[arm] = breakdown(mode, arm, d["profile"])
            ev.check(d["verified"] == PINS[k], "Different trace")
        a, b = pair["wide"], pair["jobs"]
        ev.check(a["calls"] - b["calls"] == sum(widths.values()), "Changed call count")
        pair["tokens"] = proof["tokens"]
        pair["speedup"] = a["schedule_ns"] / b["schedule_ns"]
        pair["saved_share"] = (a["schedule_ns"] - b["schedule_ns"]) / a["kernel_ns"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(a.inputs, a.git)
    target = a.inputs / "hf-job-share/summary.json"
    if a.write:
        target.write_text(json.dumps(result, indent=2) + "\n")
    ev.check(ev.read(target) == result, "Changed summary")
    print(
        "verified",
        sum(x["tokens"] for x in result.values()) * 2,
        "outputs across four traces",
    )
