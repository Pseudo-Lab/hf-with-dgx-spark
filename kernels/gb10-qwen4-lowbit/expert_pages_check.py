"""Check page-sampled Rust imports of all 80 expert matrices and eight fresh processes."""

import argparse
import json
from statistics import median

import evidence as ev
import expert_import_check as base
import mapped_grams_check as model
import retrieval_check
import search_check

OUT = ev.OUT.parent / "staged-experts"
SOURCES = base.SOURCES | {"expert_pages_check.py", "expert_pages_run.py"}
ORDER = "ABCDDCBA"
PATHS = "ABCD"
PAIRED = (
    "CcDd"  # Uppercase for separate device scratch, lowercase for pinned CPU scratch.
)
PAGE = 4096
COUNT = 80
TOTAL = 60 << 30
control = model.control


def options(i):
    ev.check(type(i) is int and 0 <= i < len(ORDER), "Wrong trial")
    return {
        "dense": "extended",
        "rust_pack": True,
        "mapped_grams": True,
        "mapped_pack": ORDER[i] != "A",
        "expert_pages": {"C": "populate-read", "D": "read"}.get(ORDER[i]),
    }


def proof(log, mode):
    """Require one private mapping per input, with all reads preceding its encoding."""
    present = mode != "A"
    count = COUNT if present else 0
    ev.check(mode in PATHS and len(log) == count, "Incomplete worker log")
    for i, event in enumerate(log):
        n = 1 << (29 if i % 2 else 30)
        touch = mode in ("C", "D")
        ev.check(
            event
            == {
                "nbytes": n,
                "populated": mode != "D",
                "touch": touch,
                "samples": n // PAGE + 1 if touch else 0,
            }
            and event["populated"] is (mode != "D")
            and event["touch"] is touch,
            "Missing expert preparation",
        )
    ev.check(
        sum(r["nbytes"] for r in log) == (TOTAL if present else 0), "Wrong payload"
    )


def audit(d, i, refs, git):
    settings = options(i)
    ev.check(
        d["page_size"] == PAGE
        and d["options"]["mapped_pack"] is settings["mapped_pack"]
        and d["options"]["expert_pages"] == settings["expert_pages"],
        "Changed page selection",
    )
    proof(d["population"], ORDER[i])
    expected = (
        [1 << (28 if j % 2 else 29) for j in range(COUNT)] if ORDER[i] != "A" else []
    )
    ev.check(d["compared"] == expected, "Missing BF16 word comparisons")
    return model.validate(d, i, refs, git, settings, SOURCES)


def order(i, paths=PATHS):
    first = paths[(i // 2) % len(paths) :] + paths[: (i // 2) % len(paths)]
    return first + first[::-1]


def verify_step(row, method, bytes_):
    ev.check(
        row["path"] == method
        and method in PATHS
        and all(
            type(v) is int and v >= 0
            for k, v in row.items()
            if k not in ("path", "pinned")
        )
        and (row["populate_ns"] > 0) == (method in ("B", "C"))
        and row["encode_ns"] > 0
        and (row["touch_ns"] > 0) == (method in ("C", "D"))
        and (row["stage_ns"] > 0) == (method == "A")
        and row["samples"] == (bytes_ // PAGE + 1 if method in ("C", "D") else 0)
        and row["total_ns"]
        == sum(row[k + "_ns"] for k in ("populate", "touch", "stage", "encode"))
        and row["major"] == row["read_bytes"] == 0,
        "Invalid first access or disk I/O",
    )


def imports(d, a, *, paired=False):
    paths = PAIRED if paired else PATHS
    ev.check(d.get("paired", False) is paired, "Unexpected comparison mode")
    refs = base.reference(a)
    retrieval_check.provenance(d, refs[0], SOURCES, a.git, builds=search_check.BUILDS)
    ev.check(
        d["mapped"] == ev.fingerprint(refs[1])
        and d["page_size"] == PAGE
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong reference",
    )
    runs = []
    for i, (row, reference) in enumerate(
        zip(d["cases"], refs[1]["experts"], strict=True)
    ):
        n = reference["identity"]["elements"] * 2
        ev.check(
            n == 1 << (29 if i % 2 else 30)
            and row["identity"] == reference["identity"]
            and row["fields"] == reference["rust"]
            and len(row["equal"]) == len(ORDER)
            and all(v is True for v in row["equal"]),
            "Different packed matrix",
        )
        for j, (step, path) in enumerate(
            zip(row["steps"], order(i, paths), strict=True)
        ):
            verify_step(
                {k: v for k, v in step.items() if k != "unready"}, path.upper(), n
            )
            if paired:
                ev.check(step["pinned"] is path.islower(), "Changed pinned mode")
                ev.check(
                    step["pinned_reads"] == (n // (64 << 20) if path.islower() else 0),
                    "Wrong pinned launch count",
                )
            else:
                ev.check(
                    "pinned" not in step and "pinned_reads" not in step,
                    "Unexpected pinned import",
                )
            base.readiness([*step["unready"], step["live"]], step["pages"])
            ev.check(
                0 <= step["head"] < PAGE
                and step["pages"] == (n + step["head"] + PAGE - 1) // PAGE
                and step["live"] == step["pages"],
                "Expected a resident mapping",
            )
            runs.append((i, j, {**step, "path": path}))
    ev.check(len(runs) == len(ORDER) * COUNT, "Expected all imports")
    return runs


def matrix_summary(runs, paths=PATHS):
    out = {}
    for mode in paths:
        first, second = [
            [r for i, j, r in runs if r["path"] == mode and j // len(paths) == half]
            for half in (0, 1)
        ]
        ev.check(len(first) == len(second) == COUNT, "Missing path")
        rows = first + second
        out[mode] = {
            "passes_s": [
                sum(x["total_ns"] for x in part) / 1e9 for part in (first, second)
            ],
            "s_per_pass": {
                k: sum(x[k + "_ns"] for x in rows) / 2e9
                for k in ("populate", "touch", "stage", "encode", "total")
            },
            "median_ms_per_gib": median(
                r["total_ns"] * (1 + i % 2) / 1e6
                for i, j, r in runs
                if r["path"] == mode
            ),
            "samples_per_pass": sum(x["samples"] for x in rows) // 2,
            "minor": sum(x["minor"] for x in rows),
        }
    return out


def starts(rows):
    ev.check(len(rows) == len(ORDER), "Expected eight starts")
    return {
        key: {
            mode: [r[key] for r, x in zip(rows, ORDER, strict=True) if x == mode]
            for mode in PATHS
        }
        for key in rows[0]
    }


def args(p):
    base.args(p)
    p.set_defaults(folder=OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / "imports.json")
    data = {"matrices": matrix_summary(imports(d, a))}
    print(
        "matrix seconds", *(data["matrices"][k]["s_per_pass"]["total"] for k in PATHS)
    )
    rows = []
    refs = control(a)
    for i in range(len(ORDER)):
        row = ev.read(a.folder / f"{i}.json")
        ev.check(row["build"] == d["build"], "Different builds")
        rows.append(audit(row, i, refs, a.git))
    data["starts"] = starts(rows)
    path = a.folder / "summary.json"
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Different page timing report")
    for k in ("load_s", "first_token_s", "six_s", "peak_gib"):
        print(k, data["starts"][k])


if __name__ == "__main__":
    main()
