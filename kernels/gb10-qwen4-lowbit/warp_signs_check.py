"""Compare sign masks from shared memory and warp registers at fixed 8/8 blocks."""

import argparse
from dataclasses import replace
from pathlib import Path

import evidence as ev
import quint_reuse_check as reuse
from evidence import check

OUT = ev.OUT.parent / "warp-signs"
NAMES = ["dual", "q88", "dual_reg", "q88_reg"]
WINDOWS = (8, 256)
PROFILE = replace(
    reuse.kernel.PROFILE,
    ptx="3efcf22efc777c93cc2220bdf927e249aee0f48f839d48e9d8b4f4e9312dc8b3",
    order=NAMES + NAMES[::-1],
    sources=reuse.SOURCES | {"warp_signs_check.py"},
    warps={k: [8, 8] for k in NAMES},
)
CHANGED = {
    "src/microscale.rs",
    "src/sign_words.rs",
    "torch-ext/gb10_qwen4_lowbit/front.py",
    "torch-ext/gb10_qwen4_lowbit/lane_tables.py",
}


def schedule(index):
    start = index % 2
    sequence = WINDOWS[start:] + WINDOWS[:start]
    jobs = []
    for j, w in enumerate(sequence):
        offset = (index // 2 + j) % 4
        order = NAMES[offset:] + NAMES[:offset]
        jobs.append([w, order + order[::-1]])
    return jobs


def measured(trace, index, prior):
    return reuse.measured(
        trace, index, prior, profile=PROFILE, windows=WINDOWS, plan=schedule
    )


def summary(groups):
    results = {}
    for w in WINDOWS:
        key = str(w)
        rows = [row[key] for row in groups]
        times = {k: sum(t[k] for t in rows) for k in NAMES}
        vs = {}
        for k in ("dual", "q88"):
            vs[k] = {
                "speed": times[k] / times[k + "_reg"],
                "wins": sum(row[k + "_reg"] < row[k] for row in rows),
            }
        results[key] = {
            "sum_layer_medians_us": times,
            "register_over_shared": vs,
            "quint_over_dual": {
                label: times["dual" + suffix] / times["q88" + suffix]
                for label, suffix in (("shared", ""), ("registers", "_reg"))
            },
            "fastest": min(NAMES, key=lambda k: (times[k], k)),
        }
    return {
        "layers": len(groups),
        "windows": results,
        "calls_per_graph": reuse.CALLS,
        "bf16_values_per_mode_window": len(groups) * reuse.CALLS * 8 * 2048,
    }


def audit(d, raw, before, git):
    check(
        d["ptx"] == PROFILE.ptx
        and d["warps"] == PROFILE.warps
        and d["ptx"] != raw["ptx"],
        "Expected the warp-mask build at identical block dimensions",
    )
    changed = {k for k in raw["source"] if raw["source"][k] != d["source"].get(k)}
    check(changed == CHANGED, "Unexpected change to source inputs")
    return reuse.audit(
        d, raw, before, git, profile=PROFILE, compare=measured, reduce=summary
    )


def verify(folder, inputs, git):
    raw, before = reuse.kernel.verify(inputs / "quint-kernel", inputs, git)
    out = audit(ev.read(folder / "measure.json"), raw, before, git)
    check(out == ev.read(folder / "summary.json"), "Different warp timings")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git))
