"""Audit cyclic W2/W3 against its classic controls and an independent expert unpack."""

import argparse
from pathlib import Path

import evidence as ev
import expert_check
import h16_answers_check as responses
import h16_check as core
import retrieval_check
import summarize
import trace_check

OUT = ev.OUT.parent / "w3-mma"
SOURCES = responses.SOURCES | {"w3_check.py", "w3_run.py"}


def prior(folder, pair, records, git, *, fit3=False):
    profile = core.FIT3 if fit3 else core.inv.BASE
    base = ev.read(folder.parent / "holdout" / "reference.json")
    control, labels = responses.paired_control(pair, profile, records, base, git)
    natural = ev.read((records if fit3 else pair) / (profile + "-answers.json"))
    ev.continuations(natural, control, ev.read(records / "lossless-plus-answers.json"))
    summarize.sources(natural, git, answers=True)
    study = ev.read(folder / (profile + ".json"))
    responses.audit(study, control, labels, git=git)
    return control, natural, study


def methods(key):
    ev.check(key in tuple("ABCD"), "Unexpected cyclic path")
    return key in ("B", "C"), key in ("C", "D")


def setup(row, control=None):
    rust, draft = methods(row["method"])
    calls = row["calls"]
    expected = core.cyclic_calls(control, rust)
    ev.check(
        len(calls) == (640 if draft else 80) and calls == expected * (len(calls) // 80),
        "Unexpected cyclic expert capture",
    )
    ev.check(
        row["rust_matrices"] == (80 if rust else 0)
        and row["draft_bytes"]
        == (expert_check.draft_bytes(expert_check.PACK) if draft else 0)
        and row["packed_layers"] == (4 if draft else 0),
        "Wrong cyclic layout or draft",
    )
    for field in ("load_s", "capture_s", "prepare_s", *(("draft_s",) if draft else ())):
        ev.check(
            ev.finite(row[field]) and row[field] > 0, "Incorrect W3 preparation time"
        )


def partial(runs, control, natural, study):
    states = {}
    expected = study["source_matrices"]
    stamps = []
    for i, (key, row) in enumerate(zip(core.ORDER[: len(runs)], runs, strict=True)):
        ev.check(
            row["method"] == key and row["index"] == i, "Unexpected crossover order"
        )
        setup(row, control)
        if i < 2:
            ev.check(row["weights"] == expected, "Changed BF16 pairs at MMA input")
        else:
            ev.check("weights" not in row, "Unexpected weight replay")
        ev.check(
            row["storage"] == core.layout(control, True)
            and row["traces_sha256"] == ev.fingerprint(control["traces"]),
            "Changed storage or cyclic generation",
        )
        core.timings(row, control, states, drafts=("C", "D"))
        if i in (0, core.ORDER.index("C")):
            ev.check(
                row["quality_sha256"] == ev.fingerprint(control["quality"]),
                "Changed cyclic answer or logit",
            )
            trace_check.answers(
                row["answers"], control["quality"]["kmmlu"], natural["answers"]
            )
            stamps.append(row["answers"])
            ev.check(stamps[0] == stamps[-1], "Changed continuation logits")
        else:
            ev.check(
                "answers" not in row and "quality_sha256" not in row,
                "Unexpected question replay",
            )


def verify(data, control, natural, study, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=core.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["control"] == study["verified"]
        and data["cache"] == control["cache"]["sha256"],
        "Wrong cache or previous cyclic response study",
    )
    ev.check(len(data["runs"]) == len(core.ORDER), "Incomplete W3 benchmark")
    partial(data["runs"], control, natural, study)
    return core.summary(data["runs"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--prior", type=Path, default=responses.OUT)
    p.add_argument("--pair", type=Path, default=core.parity.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--fit3", action="store_true")
    a = p.parse_args()
    if a.fit3:
        a.prior = a.pair = a.folder if a.folder != OUT else ev.OUT.parent / "fit3-mma"
        a.folder = a.prior
    control, natural, study = prior(a.prior, a.pair, a.records, a.git, fit3=a.fit3)
    csv = verify(ev.read(a.folder / "crossover.json"), control, natural, study, a.git)
    path = a.folder / "summary.csv"
    if a.write:
        path.write_text(csv)
    ev.check(path.read_bytes() == csv.encode(), "Stale cyclic expert summary")
    print("Verified both cyclic decoders, all 80 matrices and 96 generations")


if __name__ == "__main__":
    main()
