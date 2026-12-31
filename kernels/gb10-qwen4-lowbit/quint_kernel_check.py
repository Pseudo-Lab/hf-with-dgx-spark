"""Audit the same 80 matrices and every before/after dispatch of the warp sweep."""

import argparse
from pathlib import Path

import dual_kernel_check as dual
import evidence as ev
import stripe_kernel_check as core

OUT = ev.OUT.parent / "quint-kernel"
NAMES = ["dual", "q44", "q48", "q84", "q88"]
PROFILE = core.Profile(
    "dual",
    672,
    "69be22c4fd2ac4117370247b327c9acf474d3b94a70653d492d5dfdbdda12c53",
    dual.PROFILE.sources | {"quint_kernel_check.py", "quint_kernel_run.py"},
    NAMES + NAMES[::-1],
    {k.replace("dual84", "quint84"): v for k, v in dual.PROFILE.hits.items()},
    {label: [int(label[1]), int(label[2])] for label in NAMES[1:]},
)


def match(layer, original):
    ev.check(layer["input"] == original["input"], "Changed activation stream")
    for row, other in zip(layer["projections"], original["projections"], strict=True):
        ev.check(
            row["packed"] != other["packed"]
            and {k: v for k, v in row.items() if k not in ("packed", "prior")}
            | {"packed": row["prior"]}
            == other,
            "Changed weight, selector, activation or lookup stream",
        )
    for n in ("1", "8"):
        before = original["trials"][n]["output"]["dual"]
        after = layer["trials"][n]["output"]
        ev.check(
            set(after) == set(NAMES) and all(v == before for v in after.values()),
            "Changed graph result",
        )


def verify(folder, root, git):
    data = ev.read(folder / "measure.json")
    result = core.audit(data, dual.inputs(root, git)[0], git, PROFILE)
    ev.check(result == ev.read(folder / "summary.json"), "Changed warp summary")
    other, base = dual.verify(root / "dual-kernel", root, git)
    for k in ("expert_bytes", "experts", "layers", "weights", "dense_values"):
        ev.check(result[k] == base[k], "Changed " + k)
    for x, y in zip(data["layers"], other["layers"], strict=True):
        match(x, y)
    return data, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git)[1])
