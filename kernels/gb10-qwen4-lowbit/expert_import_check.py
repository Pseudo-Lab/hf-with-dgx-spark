"""Compare three expert import paths with a resident Qwen4 input matrix."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import mapped_pack_check as prior
import retrieval_check
import search_check

OUT = ev.OUT.parent / "expert-import"
SOURCES = prior.SOURCES | {"expert_import_check.py", "expert_import_run.py"}
ORDERS = ("ABCCBA", "BCAACB", "CABBAC")
PATHS = "ABC"


def order(i):
    # Each shape gets each path first and last in successive groups of three layers.
    return ORDERS[(i // 2) % 3]


def args(p):
    prior.prior.old.scan.COMMON.q.args(p)
    p.add_argument("--scan", type=Path, default=prior.prior.old.scan.OUT)
    p.add_argument("--packed", type=Path, default=prior.prior.old.OUT)
    p.add_argument("--mapped", type=Path, default=prior.OUT)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)


def reference(a):
    refs = prior.control(a)
    proof = ev.read(a.mapped / "verify.json")
    prior.verify(proof, refs, a.git)
    return refs[0], proof


def validate_timing(d, method):
    ev.check(
        d["path"] == method
        and set(d)
        == {
            "path",
            "clone_ns",
            "transfer_ns",
            "encode_ns",
            "encode_cuda_ns",
            "major",
            "read_bytes",
        }
        and all(type(v) is int and v >= 0 for k, v in d.items() if k != "path")
        and (d["clone_ns"] > 0) == (method == "A")
        and (d["transfer_ns"] > 0) == (method != "B")
        and d["encode_ns"] > 0
        and d["encode_cuda_ns"] > 0
        and d["major"] == d["read_bytes"] == 0,
        "Wrong path, missing event or file I/O in a resident interval",
    )


TRIES = 4


def readiness(observed, pages):
    ev.check(
        type(observed) is list
        and 1 <= len(observed) <= TRIES
        and all(type(v) is int and 0 <= v <= pages for v in observed)
        and all(v < pages for v in observed[:-1])
        and observed[-1] == pages,
        "Missing, retried a complete range or failed to cover the matrix",
    )


def verify(d, refs, git):
    source, proof = refs
    retrieval_check.provenance(d, source, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["mapped"] == ev.fingerprint(proof)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and type(d["views_ns"]) is int
        and d["views_ns"] > 0
        and d["page_bytes"] == 4096
        and len(d["cases"]) == 80,
        "Wrong reference or mapping",
    )
    total = 0
    runs = []
    for i, (c, matrix) in enumerate(zip(d["cases"], proof["experts"], strict=True)):
        identity = matrix["identity"]
        n = identity["elements"] * 2
        ev.check(
            c["identity"] == identity
            and c["fields"] == matrix["rust"]
            and type(c["head"]) is int
            and 0 <= c["head"] < 4096
            and c["pages"] == (c["head"] + n + 4095) // 4096
            and c["resident"] == c["pages"]
            and type(c["before"]) is int
            and 0 <= c["before"] <= c["pages"]
            and type(c["populate_ns"]) is int
            and c["populate_ns"] > 0
            and c["equal"] == [True] * 6
            and all(v is True for v in c["equal"]),
            "Changed packed field, measurement or source residency",
        )
        readiness(c["attempts"], c["pages"])
        total += n
        for j, (v, key) in enumerate(zip(c["steps"], order(i), strict=True)):
            validate_timing(v, key)
            runs.append((i, j, v))
    ev.check(total == 60 * 2**30 and len(runs) == 480, "Missing projections")
    return summary(d, runs)


def summary(d, runs):
    out = {
        "extra_populates": sum(len(c["attempts"]) - 1 for c in d["cases"]),
        "views_s": d["views_ns"] / 1e9,
        "initial_pages": sum(c["before"] for c in d["cases"]),
        "total_pages": sum(c["pages"] for c in d["cases"]),
        "populate_s": sum(c["populate_ns"] for c in d["cases"]) / 1e9,
    }
    for tag, parity in [("all", None), ("gate_up", 0), ("down", 1)]:
        table = {}
        for method in PATHS:
            measures = [
                (j, v)
                for i, j, v in runs
                if (parity is None or i % 2 == parity) and v["path"] == method
            ]
            values = {
                k[:-3] + "_s": sum(v[k] for j, v in measures) / 2e9
                for k in ("clone_ns", "transfer_ns", "encode_ns", "encode_cuda_ns")
            }

            def full(j, v):
                return v["clone_ns"] + v["transfer_ns"] + v["encode_ns"]

            values["total_s"] = sum(full(j, v) for j, v in measures) / 2e9
            values["forward_s"] = sum(full(j, v) for j, v in measures if j < 3) / 1e9
            values["reverse_s"] = sum(full(j, v) for j, v in measures if j >= 3) / 1e9
            table[method] = values
        out[tag] = table
    # The same mapping is deliberately retained for all six observations.
    # Separate the first method from later accesses to that mapping.
    out["by_order"] = {}
    for sequence in ORDERS:
        values = []
        for j in range(6):
            times = [
                (v["clone_ns"] + v["transfer_ns"] + v["encode_ns"])
                * (2 if i % 2 else 1)
                for i, position, v in runs
                if position == j and order(i) == sequence
            ]
            values.append(median(times) / 1e6)
        out["by_order"][sequence] = {
            "cases": len(times),
            "median_ms_per_gib": values,
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    summary = verify(ev.read(a.folder / "timing.json"), reference(a), a.git)
    raw = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Stale expert import comparison")
    print("Resident seconds per 80 projections", summary["all"])


if __name__ == "__main__":
    main()
