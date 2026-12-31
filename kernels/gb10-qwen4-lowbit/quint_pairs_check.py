"""Compare whole BF16 pair loads and two sign layouts at fixed warp counts."""

import argparse
from dataclasses import replace
from pathlib import Path

import evidence as ev
import quint_digits_check as digits
import quint_reuse_check as reuse
from evidence import check

OUT = ev.OUT.parent / "quint-pairs"
MODES = ["pair16", "pair8", "pair16d", "pair8d"]
NAMES = ["q48", "q48_digits"] + ["q48_" + k for k in MODES]
PROFILE = replace(
    digits.PROFILE,
    order=NAMES + NAMES[::-1],
    ptx="a43ca14a30057d2a3ba4863fc7311ba21b9c4a39006d9d13cbf276102f11df93",
    sources=digits.PROFILE.sources | {"quint_pairs_check.py"},
    warps={k: [4, 8] for k in NAMES},
)


def schedule(index):
    start = index % 2
    windows = digits.WINDOWS[start:] + digits.WINDOWS[:start]
    jobs = []
    for i, w in enumerate(windows):
        j = (index // 2 + i) % len(NAMES)
        half = NAMES[j:] + NAMES[:j]
        jobs.append([w, half + half[::-1]])
    return jobs


def measured(trace, index, prior):
    return reuse.measured(
        trace, index, prior, profile=PROFILE, windows=digits.WINDOWS, plan=schedule
    )


def summary(groups):
    check(len(groups) == 40, "Missing layers")
    result = {}
    for w in digits.WINDOWS:
        rows = [g[str(w)] for g in groups]
        totals = {k: sum(row[k] for row in rows) for k in NAMES}
        changes = {}
        for name in NAMES[2:]:
            for ref in ("q48", "q48_digits"):
                changes[name + "_over_" + ref] = {
                    "speed": totals[ref] / totals[name],
                    "wins": sum(row[ref] > row[name] for row in rows),
                }
        result[str(w)] = {
            "sum_layer_medians_us": totals,
            "differences": changes,
            "fastest": min(NAMES, key=lambda n: (totals[n], n)),
        }
    return {
        "layers": len(groups),
        "windows": result,
        "calls_per_graph": reuse.CALLS,
        "bf16_values_per_mode_window": 40 * reuse.CALLS * 8 * 2048,
    }


def audit(d, raw, before, git):
    check(
        d["ptx"] == PROFILE.ptx and d["warps"] == PROFILE.warps,
        "Unexpected pair kernel",
    )
    changed = {k for k in raw["source"] if raw["source"][k] != d["source"].get(k)}
    check(changed == digits.CHANGED, "Unexpected weight changes")
    out = reuse.audit(
        d, raw, before, git, profile=PROFILE, compare=measured, reduce=summary
    )
    if git:
        digits.old_kernels(
            d["revision"],
            previous="a7ec289ac1f01b40efde4f4950aa10747eef0004",
            count=607,
            policies=tuple(v.encode("ascii") for v in MODES),
        )
    return out


def verify(folder, inputs, git):
    raw, before = reuse.kernel.verify(inputs / "quint-kernel", inputs, git)
    result = audit(ev.read(folder / "measure.json"), raw, before, git)
    check(result == ev.read(folder / "summary.json"), "Changed pair timings")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git))
