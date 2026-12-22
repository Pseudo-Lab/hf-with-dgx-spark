"""Recheck coverage of W4 vocabulary score intervals on fixed model activations."""

import argparse
import json
from pathlib import Path

import affine_head_check as head
import evidence as ev
import retrieval_check
import search_check

OUT = head.OUT.parent / "head-envelope"
METHODS = ("affine-head", "native-head")
STRESS = (
    "equal",
    "signed",
    "tiny",
    "limit",
    "single",
    "range",
    "alternating",
    "fallback",
)
SOURCES = head.SOURCES | {"head_envelope_check.py", "head_envelope_run.py"}


def priors(root, git):
    history = {}
    for k in METHODS:
        data = ev.read(root / k / "result.json")
        head.verify(data, root, git, native=k == "native-head")
        anchors = {
            v["key"][0]: v["checks"] for v in data["runs"][:4] if v["key"].endswith("S")
        }
        history[k] = (data, anchors)
    return history


def summarize(records, shape, expected=None):
    ev.check(len(records) == len(shape) > 0, "Missing bound checks")
    total = {
        k: 0
        for k in (
            "positions",
            "scores",
            "kept",
            "changed",
            "unmasked",
            "without_eos",
            "bad_upper",
            "bad_lower",
            "tie",
            "forced",
        )
    }
    for rec, n in zip(records, shape, strict=True):
        ev.check(
            type(n) is int
            and 1 <= n <= 8
            and set(rec) == set(total)
            and all(type(v) is int and v >= 0 for v in rec.values())
            and rec["positions"] == n
            and rec["scores"] == n * ev.V
            and n <= rec["kept"] <= n * ev.V
            and rec["changed"] <= n * ev.V
            and max(rec["without_eos"], rec["unmasked"], rec["tie"], rec["forced"]) <= n
            and rec["bad_upper"] == rec["bad_lower"] == 0,
            "Invalid or incomplete interval check",
        )
        for key in total:
            total[key] += rec[key]
    if expected is not None:
        ev.check(
            [[r["positions"], r["kept"]] for r in records] == expected
            and not total["forced"],
            "Mismatched measured survivors",
        )
    else:
        ev.check(
            shape == list(range(1, 9))
            and total["forced"] == 1
            and all(
                t["forced"] == int(i == 8)
                and t["tie"] >= 1
                and t["kept"] >= ev.V * (1 + int(i == 8)) + i - 1 - int(i == 8)
                for i, t in enumerate(records, 1)
            ),
            "Missing equal or out-of-range stress tests",
        )
    return total


def verify(d, root, git):
    ref, _, sha, serial, base = head.sources(root, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    prior = priors(root, git)
    cases = [(a, n) for a in "AC" for n in head.duo.CASES]
    names = [a + "-" + n for a, n in cases]
    ev.check(
        d["checkpoint"] == d["after"] == sha
        and d["baseline"] == base["verified"]
        and d["serial"] == serial["verified"]
        and d["priors"] == {k: v[0]["verified"] for k, v in prior.items()}
        and d["stress"] == list(STRESS)
        and set(d["cases"]) == set(names + ["stress"])
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Wrong model, controls or build",
    )
    out = {}
    for label, (a, n) in zip(names + ["stress"], cases + [(None, None)], strict=True):
        row = d["cases"][label]
        ev.sha(row["activations"])
        ev.sha(row["reference"])
        ev.check(
            set(row) == {"activations", "reference", *METHODS}, "Changed diagnostics"
        )
        out[label] = {}
        for k in METHODS:
            expected = None
            shape = list(range(1, 9))
            if a:
                anchor = prior[k][1][a][n]["micro"]
                ev.check(row["activations"] == anchor["sha"], "Different hidden inputs")
                expected = anchor["rows"]
                shape = [p[0] for p in expected]
            out[label][k] = summarize(row[k], shape, expected)
    for k in METHODS:
        out.setdefault("model", {})[k] = {
            f: sum(out[tag][k][f] for tag in names) for f in out[names[0]][k]
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    report = verify(ev.read(a.folder / "result.json"), a.inputs, a.git)
    body = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(body)
    ev.check(path.read_text() == body, "Stale envelope report")
    print(report["model"])
