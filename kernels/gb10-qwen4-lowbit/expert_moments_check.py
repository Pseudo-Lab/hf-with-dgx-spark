"""Audit analytic expert-output moments against the fixed W3 and BF16 bytes."""

import argparse
import math
import re
from pathlib import Path

import evidence as ev
import role_axis_check as anchor
import summarize

OUT = ev.OUT.parent / "expert-moments"
SOURCES = (
    "expert_moments_check.py",
    "expert_moments.py",
    "expert_moments_run.py",
    "role_axis_run.py",
    "role_axis_check.py",
    anchor.MOMENTS,
)
MODES = ("base", "row", "power", "blocks", "column", "joint", "joint_power")
SIZE = 2048 * 4 + 512


def control():
    # Use the base of the full conversion, not a fit on a single expert.
    # The frozen H16 shard audit saved all five buffers of that W3 base.
    path = ev.OUT.parent
    d = ev.read(path / "h16-shards" / "shards.json")
    run = ev.read(path / "basalt-speed" / "mtp.json")
    for data in (d, run):
        ev.check(
            data["verified"]
            == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
            "Prior payload changed",
        )
    ev.check(
        d["verified"]
        == "a7d145e6951601dfa3c6fed4d150d0e6fe951fb0237668e730e4f241868e0a40"
        and run["verified"]
        == "2b7442297918b5ac7df27943d234339dc1194cb8fc778921ce0b5c37dbb176ae",
        "Changed cache control",
    )
    rows = d["rows"]
    isolated = anchor.control()["rows"][1::2]
    changes = []
    for z, r in zip(rows, isolated, strict=True):
        ev.check(z["input_sha256"] == r["input_sha256"], "Different BF16 weights")
        if z["old_vs_cache"]["base"][1] != r["decoded_sha256"][-1]:
            changes.append((z["layer"], z["expert"], z["part"]))
    ev.check(
        changes == [(4, 55, "down"), (26, 125, "gate_up"), (31, 234, "gate_up")],
        "Changed single-expert comparison",
    )
    return d, run["source"]


def audit_row(row, i, old):
    ev.check(
        row["layer"] == i and row["expert"] == anchor.cyclic.index(i), "Changed expert"
    )
    up, down = old[2 * i : 2 * i + 2]
    for digests, ref in zip(row["buffers"], (up, down), strict=True):
        ev.check(
            digests
            == {
                n: ref["shard"]["base." + n]
                for n in ("low", "high", "bias", "scale", "column")
            },
            "Different W3 buffers",
        )
    for key in ("scale", "column"):
        ev.check(
            row["buffers"][1][key] == row["cases"]["base"][key],
            "Changed baseline factors",
        )
    ev.check(
        row["input"] == [r["input_sha256"] for r in (up, down)]
        and row["up"] == up["old_vs_cache"]["base"][1]
        and row["cases"]["base"]["down"] == down["old_vs_cache"]["base"][1],
        "Wrong matrices or original decoding",
    )
    ev.sha(row["gain"])
    ev.sha(row["fixed"])
    ev.check(set(row["cases"]) == set(MODES), "Missing fit")
    base = row["cases"]["base"]
    for k in MODES:
        z = row["cases"][k]
        ref, own, dot = z["terms"]
        ev.check(
            all(ev.finite(x) and x > 0 for x in (ref, own, dot))
            and ref == base["terms"][0]
            and dot**2 <= ref * own
            and ev.finite(z["abs_energy"])
            and abs(ref - own)
            <= z["abs_energy"] + 1e-9 * ref
            <= ref + own + 1e-8 * ref,
            "Invalid second moments",
        )
        for name in ("down", "scale", "column"):
            ev.sha(z[name])
        for name, size in (("scale", 2048 * 4), ("column", 512)):
            n = z[name + "_changes"]
            ev.check(
                type(n) is int
                and 0 <= n <= size
                and (n == 0) == (z[name] == base[name]),
                "Invalid factor change count",
            )
        same_scale = k in ("base", "column")
        same_column = k in ("base", "row", "power", "blocks")
        ev.check(
            (z["scale"] == base["scale"]) == same_scale
            and (z["column"] == base["column"]) == same_column
            and (same_column or z["column"] == row["cases"]["column"]["column"]),
            "Unrelated scale or column changed",
        )


def report(d, git):
    parent, source = control()
    ev.check(d["cache"] == source, "Different full conversion")
    ev.check(
        d["verified"] == ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        and re.fullmatch("[0-9a-f]{40}", d["commit"])
        and d["revision"] == ev.REVISION
        and d["control"] == parent["verified"]
        and set(d["source"]) == set(SOURCES),
        "Invalid evidence",
    )
    for key, v in d["source"].items():
        ev.sha(v)
        if git:
            ev.check(
                summarize.historical(d["commit"], ev.HERE / key) == v,
                "Different source",
            )
    rows = d["rows"]
    ev.check(len(rows) == 40, "Missing layer")
    for i, row in enumerate(rows):
        audit_row(row, i, parent["rows"])

    def sse(row, k):
        r, y, c = row["cases"][k]["terms"]
        return r + y - 2 * c

    out = {}
    for k in MODES:
        data = [r["cases"][k] for r in rows]
        r, y, c = map(math.fsum, zip(*(v["terms"] for v in data), strict=True))
        out[k] = {
            "normalized_error": math.fsum(sse(row, k) for row in rows) / r,
            "energy": y / r,
            "relative_abs_energy": math.fsum(v["abs_energy"] for v in data) / r,
            "cosine": c / math.sqrt(r * y),
            "wins": sum(sse(row, k) < sse(row, "base") for row in rows),
            "scale_changes": sum(v["scale_changes"] for v in data),
            "column_changes": sum(v["column_changes"] for v in data),
        }
    return {"cases": out, "factor_bytes": len(rows) * SIZE * 2}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    summary = report(ev.read(a.folder / "sample.json"), a.git)
    ev.check(summary == ev.read(a.folder / "summary.json"), "Wrong moment summary")
    for key, data in summary["cases"].items():
        print(key, round(data["normalized_error"], 8), data["wins"])
