"""Check the Walsh table or shared dictionaries against the first H16 run."""

import argparse
from pathlib import Path

import evidence as ev
import expert_check
import h16_check as core
import retrieval_check

OUT = ev.OUT.parent / "h16-table"
SOURCES = core.SOURCES | {"h16_table_check.py", "h16_table_run.py", "expert_check.py"}
TABLE = 65536


def prior(folder, pair, records, git):
    control, natural = core.controls(pair, records, git)
    study = ev.read(folder / "crossover.json")
    csv = core.evaluate(study, control, natural, git=git)
    ev.check(csv.encode() == (folder / "summary.csv").read_bytes(), "Stale H16 control")
    return control, natural, study


def methods(key):
    ev.check(key in tuple("ABCD"), "Unexpected H16 path")
    return key in ("B", "C"), key in ("C", "D")


def setup(row, *, shared=False):
    table, draft = methods(row["method"])
    calls = row["calls"]
    if shared:
        ev.check(
            len(calls) == (640 if draft else 80),
            "Expected one or eight complete graphs",
        )
    variant = ["ps_up", "ps_down"] if shared else ["pw_up", "pw_down"]
    expected = variant if table else ["ph_up", "ph_down"]
    ev.check(
        len(calls) >= 80
        and len(calls) % 80 == 0
        and calls == expected * (len(calls) // 2),
        "Unexpected Rust expert capture",
    )
    ev.check(
        row["table_bytes"] == (TABLE if table and not shared else 0)
        and row["draft_bytes"]
        == (expert_check.draft_bytes(expert_check.PACK) if draft else 0)
        and row["packed_layers"] == (4 if draft else 0),
        "Wrong H16 table or draft",
    )
    for field in ("load_s", "capture_s", "prepare_s", *(("draft_s",) if draft else ())):
        ev.check(
            ev.finite(row[field]) and row[field] > 0, "Incorrect H16 preparation time"
        )


def partial(runs, control, study, *, shared=False):
    states = {}
    ref = study["runs"]
    # Carry the original short cache stamps over as well as the long ones.
    core.timings(ref[0], control, states)
    expected = ref[1]["before"]
    ev.check(
        len(expected) == 80 and expected == ref[1]["after"], "Changed native expert"
    )
    for i, (key, row) in enumerate(zip(core.ORDER[: len(runs)], runs, strict=True)):
        ev.check(
            row["method"] == key and row["index"] == i, "Unexpected crossover order"
        )
        setup(row, shared=shared)
        if i < 2:
            ev.check(row["weights"] == expected, "Changed BF16 pairs at MMA input")
        else:
            ev.check("weights" not in row, "Unexpected weight replay")
        ev.check(
            row["storage"] == core.layout(control, True)
            and row["traces_sha256"] == ev.fingerprint(control["traces"]),
            "Changed storage or H16 generation",
        )
        core.timings(row, control, states, drafts=("C", "D"))
        if i == core.ORDER.index("C"):
            ev.check(
                row["quality_sha256"] == ev.fingerprint(control["quality"])
                and row["answers"] == ref[3]["answers"],
                "Changed H16 answer or logit",
            )
        else:
            ev.check(
                "answers" not in row and "quality_sha256" not in row,
                "Unexpected question replay",
            )


def verify(data, control, study, git, *, shared=False):
    retrieval_check.provenance(data, control, SOURCES, git, builds=core.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["control"] == study["verified"]
        and data["cache"] == control["cache"]["sha256"],
        "Wrong cache or first H16 study",
    )
    ev.check(len(data["runs"]) == len(core.ORDER), "Incomplete table benchmark")
    partial(data["runs"], control, study, shared=shared)
    return core.summary(data["runs"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--prior", type=Path, default=core.OUT)
    p.add_argument("--pair", type=Path, default=core.parity.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--shared", action="store_true")
    a = p.parse_args()
    if a.shared and a.folder == OUT:
        a.folder = OUT.parent / "h16-shared"
    control, _, study = prior(a.prior, a.pair, a.records, a.git)
    csv = verify(
        ev.read(a.folder / "crossover.json"), control, study, a.git, shared=a.shared
    )
    path = a.folder / "summary.csv"
    if a.write:
        path.write_text(csv)
    ev.check(path.read_bytes() == csv.encode(), "Stale H16 table summary")
    print("Verified both H16 decoders, all 80 matrices and 96 generations")


if __name__ == "__main__":
    main()
