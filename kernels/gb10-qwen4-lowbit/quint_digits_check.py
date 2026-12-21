"""Compare independent digit extraction and a bounded reciprocal at 4/8 warps."""

import argparse
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import evidence as ev
import quint_reuse_check as reuse
from evidence import check

OUT = ev.OUT.parent / "quint-digits"
NAMES = ["dual", "q48", "q48_digits", "q48_mul"]
WINDOWS = (8, 256)
PROFILE = replace(
    reuse.kernel.PROFILE,
    ptx="f02f345dfcdd5f4705e94d73548d7ec8c84e4de504a4a5ee6a29d167fb3ba721",
    order=NAMES + NAMES[::-1],
    sources=reuse.SOURCES | {"quint_digits_check.py"},
    warps={k: [8, 8] if k == "dual" else [4, 8] for k in NAMES},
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
        for k, control in (
            ("q48", "dual"),
            ("q48_digits", "q48"),
            ("q48_mul", "q48"),
            ("q48_mul", "q48_digits"),
        ):
            vs[k + "_over_" + control] = {
                "speed": times[control] / times[k],
                "wins": sum(row[k] < row[control] for row in rows),
            }
        results[key] = {
            "sum_layer_medians_us": times,
            "differences": vs,
            "fastest": min(NAMES, key=lambda k: (times[k], k)),
        }
    return {
        "layers": len(groups),
        "windows": results,
        "calls_per_graph": reuse.CALLS,
        "bf16_values_per_mode_window": len(groups) * reuse.CALLS * 8 * 2048,
    }


def old_kernels(
    rev,
    *,
    previous="df406a013614402bf64e0ae70be2107f0e669f24",
    count=603,
    policies=(b"mul", b"digits"),
):
    """Ignore generated function numbering, not register usage or opcode changes."""

    def read(version):
        data = subprocess.check_output(
            [
                "git",
                "show",
                version + ":kernels/" + ev.HERE.name + "/" + reuse.kernel.core.DEVICE,
            ],
            cwd=ev.HERE,
        )
        entries = {}
        for m in re.finditer(rb"(?ms)^\.visible \.entry (\w+)\(.*?^}", data):
            name = m[1]
            check(name not in entries, "Duplicate PTX kernel")
            body = re.sub(rb"//[^\n]*", b"", m[0])
            body = re.sub(
                rb"(__local_depot|\$L__BB|\$L__func_end|\$L__tmp|\$L__pcrel_hi|\$L__pcrel_lo)\d+",
                rb"\1",
                body,
            )
            entries[name] = body
        return entries

    old = read(previous)
    new = read(rev)
    check(
        len(old) == count
        and len(new) == count + 2 * len(policies)
        and all(new.get(k) == v for k, v in old.items()),
        "Previous PTX instructions changed",
    )
    check(
        set(new) - set(old)
        == {b"quint84_" + a + b"_" + b for a in policies for b in (b"up", b"down")},
        "Wrong direct entry set",
    )


def audit(d, raw, before, git):
    check(
        d["ptx"] == PROFILE.ptx
        and d["warps"] == PROFILE.warps
        and d["ptx"] != raw["ptx"],
        "Expected the direct digit build and fixed 4/8 schedule",
    )
    changed = {k for k in raw["source"] if raw["source"][k] != d["source"].get(k)}
    check(changed == CHANGED, "Unexpected change to source inputs")
    result = reuse.audit(
        d, raw, before, git, profile=PROFILE, compare=measured, reduce=summary
    )
    if git:
        old_kernels(d["revision"])
    return result


def verify(folder, inputs, git):
    raw, before = reuse.kernel.verify(inputs / "quint-kernel", inputs, git)
    out = audit(ev.read(folder / "measure.json"), raw, before, git)
    check(out == ev.read(folder / "summary.json"), "Different digit timings")
    return out


def exhaustive():
    """All numerators after exactly one full-width division, including corrupt words."""
    scale = 1 << 32
    reciprocal = 51_130_564
    n = (scale - 1) // 84 + 1
    if reciprocal * 84 - scale != 80 or 80 * (n - 1) >= scale:
        raise AssertionError("Invalid reciprocal bound")
    for x in range(n):
        q = (x * reciprocal) >> 32
        if divmod(x, 84) != (q, x - q * 84):
            raise AssertionError(x)
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--exhaustive",
        action="store_true",
        help="Check all 51,130,564 reduced quotients and remainders",
    )
    a = p.parse_args()
    if a.exhaustive:
        print(exhaustive(), "checked reduced numerators")
    print(verify(a.folder, a.inputs, a.git))
