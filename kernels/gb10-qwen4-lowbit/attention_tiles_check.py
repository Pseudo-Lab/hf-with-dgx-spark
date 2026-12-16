"""Check all attention projection layouts, controls and paired GPU times offline."""

import argparse
import csv
import io
from itertools import permutations
from pathlib import Path
from statistics import median

import evidence as ev
import lane_check as grid
import retrieval_check

OUT = ev.OUT.parent / "attention-tiles"
GROUPS = {
    "qkv_z": ("in_proj_qkv", "in_proj_z"),
    "out_proj": ("out_proj",),
    "q_proj": ("q_proj",),
    "o_proj": ("o_proj",),
}
SHAPES = {**grid.SHAPES, "q_proj": (8192, 2048), "o_proj": (2048, 4096)}
SEEDS = {"qkv_z": 0, "out_proj": 2, "q_proj": 3, "o_proj": 4}
SPARSE = (3, 7, 11, 15, 19, 23, 31, 39)
SOURCES = grid.SOURCES | {
    "retrieval_check.py",
    "attention_tiles.py",
    "attention_tiles_check.py",
}
WARMUPS = 256
REPLAYS = 32
WARPS = [
    [1, 8, 2],
    [2, 1, 4],
    [4, 4, 1],
    [6, 8, 8],
    [8, 8, 1],
    [10, 2, 4],
    [12, 1, 4],
    [14, 1, 8],
    [16, 8, 8],
]


# Exclude all layers searched in the vector-load pilot. Keep both
# sparse attention layers that remain. Do not count them as eight.
HELD_LINEAR = (1, 5, 10, 14, 18, 26, 30, 38)
HELD_SPARSE = (3, 35)
VECTOR_WARPS = [[d, 1, 4] if 2 <= d <= 8 else [d, i, o] for d, i, o in WARPS]


def methods(name, *, vectors=False):
    return (
        ("prior", "split", "candidate")
        if name == "qkv_z" and not vectors
        else ("prior", "candidate")
    )


def schedule(name, *, vectors=False):
    choices = list(permutations(methods(name, vectors=vectors)))
    return [list(choices[i % len(choices)]) for i in range(grid.ROUNDS)]


def layers(name, *, vectors=False):
    if name in ("q_proj", "o_proj"):
        return (HELD_SPARSE if vectors else SPARSE), "self_attn"
    return (HELD_LINEAR if vectors else grid.LAYERS), "linear_attn"


def layout(name, group, controls, *, vectors=False):
    weights = set(GROUPS[name])
    count = len(group["layers"])
    ev.check(
        group["layers"] == list(layers(name, vectors=vectors)[0])
        and group["order"] == schedule(name, vectors=vectors)
        and set(group["source"]) == weights
        and set(group["storage"]) == {"prior", "candidate"},
        "Projection sources or order changed",
    )
    for key, hashes in group["source"].items():
        ev.check(len(hashes) == count, "Missing layers")
        for digest in hashes:
            ev.sha(digest)
        if key in controls:
            ev.check(hashes == controls[key]["source"], "Different projection weights")
    for tag, parts in group["storage"].items():
        ev.check(set(parts) == weights, "Incomplete projection storage")
        for key, row in parts.items():
            compact = vectors or key == "in_proj_qkv" or tag == "candidate"
            m, k = SHAPES[key]
            size = count * m * k
            side = row["side"]
            ev.check(
                row["bits"] == (11 if compact else 12)
                and type(side) is int
                and 0 <= side <= size
                and side % (64 if compact else 128) == 0
                and row["bytes"] == size * (46 if compact else 49) // 32 + side
                and row["restored"] == ev.fingerprint(group["source"][key]),
                "Incorrect layout or restoration",
            )
    if vectors:
        ev.check(
            group["storage"]["prior"] == group["storage"]["candidate"],
            "Vectorization changed storage",
        )
    if name == "qkv_z":
        ev.check(
            group["storage"]["prior"]["in_proj_qkv"]
            == group["storage"]["candidate"]["in_proj_qkv"],
            "Changed QKV layout",
        )


def contrast(a, b):
    ratio = [x / y for x, y in zip(a, b, strict=True)]
    return [
        round(median(ratio), 5),
        round(min(ratio), 5),
        round(max(ratio), 5),
        sum(v > 1 for v in ratio),
    ]


def check_repeat(data, earlier, git):
    ev.check(
        data["earlier"] == earlier["verified"] and data["warmups"] == WARMUPS,
        "Missing earlier run or warm-up",
    )
    for name, group in data["groups"].items():
        prior = earlier["groups"][name]
        ev.check(
            all(
                group[key] == prior[key]
                for key in ("source", "storage", "layers", "order")
            ),
            "The projections, storage or order changed",
        )
        for row, old in zip(group["cases"], prior["cases"], strict=True):
            ev.check(
                all(row[key] == old[key] for key in ("positions", "input", "control")),
                "Different activation or output",
            )
    if git:
        import summarize

        for name in ("qkv.py", "pairs.py", "lanes.py", "device.ptx"):
            p = ev.HERE / "torch-ext" / "gb10_qwen4_lowbit" / name
            a, b = [
                item["build"][ev.HERE.name]["kernel"]["commit"]
                for item in (data, earlier)
            ]
            ev.check(
                summarize.historical(a, p) == summarize.historical(b, p),
                "Changed implementation " + name,
            )


def report(data, reference, *, git, earlier=None, vectors=False):
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    if vectors:
        ev.check(
            earlier is None
            and "earlier" not in data
            and data["warmups"] == WARMUPS
            and data["shared_warps"] == 8
            and data["vector_warps"] == VECTOR_WARPS,
            "Unexpected vector run",
        )
    elif earlier is None:
        ev.check(
            not {"earlier", "warmups"} & data.keys(), "Missing original projections"
        )
    else:
        report(earlier, reference, git=git)
        check_repeat(data, earlier, git)
    ev.check(
        data["rounds"] == grid.ROUNDS
        and data["repeats"]
        == (REPLAYS if vectors or earlier is not None else grid.REPEATS)
        and data["warps"] == WARPS
        and set(data["groups"]) == GROUPS.keys(),
        "Projection measurement design changed",
    )
    controls = (
        {}
        if vectors
        else {
            g["name"]: g
            for g in ev.read(grid.OUT / "rows.json")["groups"]
            if g["bits"] == 12
        }
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "operation",
            "positions",
            "elements",
            "scalar_us" if vectors else "prior_us",
            "vector_us" if vectors else "rust_us",
            "scalar_over_vector" if vectors else "prior_over_rust",
            "min",
            "max",
            "wins",
            *(
                []
                if vectors
                else [
                    "split_us",
                    "split_over_rust",
                    "split_min",
                    "split_max",
                    "split_wins",
                ]
            ),
        ]
    )
    for name, matrices in GROUPS.items():
        group = data["groups"][name]
        layout(name, group, controls, vectors=vectors)
        n = len(group["layers"])
        total = n * sum(SHAPES[key][0] for key in matrices)
        scale = 1000 / (n * data["repeats"])
        for d, row in zip(grid.WIDTHS, group["cases"], strict=True):
            ev.sha(row["input"])
            ev.sha(row["control"])
            if not vectors and name in ("qkv_z", "out_proj"):
                previous = controls[matrices[0]]["cases"][d - 1]
                ev.check(
                    row["input"] == previous["input"], "Input seed or order changed"
                )
                if name == "out_proj":
                    ev.check(
                        row["control"] == previous["control"], "Changed GEMV control"
                    )
            runs = row["runs"]
            ev.check(
                d == row["positions"]
                and set(runs) == set(methods(name, vectors=vectors)),
                "Missing width or variant",
            )
            for run in runs.values():
                ev.check(
                    run["output"] == row["control"]
                    and len(run["ms"]) == grid.ROUNDS
                    and all(ev.finite(ms) and ms > 0 for ms in run["ms"]),
                    "Output bits changed or bad timing",
                )
            a, b = [runs[key]["ms"] for key in ("prior", "candidate")]
            split = [] if vectors else [""] * 5
            if "split" in runs:
                c = runs["split"]["ms"]
                split = [round(scale * median(c), 4), *contrast(c, b)]
            writer.writerow(
                [
                    name,
                    d,
                    total * d,
                    round(scale * median(a), 4),
                    round(scale * median(b), 4),
                    *contrast(a, b),
                    *split,
                ]
            )
    return buf.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--git", action="store_true")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--vectors",
        action="store_true",
        help="Check the held-out vector read comparison",
    )
    group.add_argument(
        "--steady", action="store_true", help="Check sustained projections"
    )
    cli.add_argument("--first", type=Path, default=OUT)
    a = cli.parse_args()
    if a.vectors and a.folder == OUT:
        a.folder = OUT / "vectors"
    if a.steady and a.folder == OUT:
        a.folder = OUT / "steady"
    path = a.folder / "summary.csv"
    text = report(
        ev.read(a.folder / "tiles.json"),
        ev.read(a.records / "reference.json"),
        git=a.git,
        vectors=a.vectors,
        earlier=ev.read(a.first / "tiles.json") if a.steady else None,
    )
    if a.write:
        path.write_text(text)
    ev.check(text == path.read_text(), "Rebuild attention projection summary")
    print(text, end="")
