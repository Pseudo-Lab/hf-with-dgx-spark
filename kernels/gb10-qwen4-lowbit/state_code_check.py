"""Check all 24 concurrent code prompts, including the original BF16 reference."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import search_check
import spark_local_check as code
import state_period_check as state

OUT = code.OUT.parent / "state-code"
MODELS = (code.fidelity.EXACT, "ring-mid", "channel4")
SOURCES = (
    code.SOURCES
    | state.SOURCES
    | {
        "logit_stream.py",
        "state_code_run.py",
        "state_code_check.py",
    }
)
ORDER = ("triton", "p4w16", "p4w16", "triton")
SIZE = 8
WAVES = tuple(s for n, _, s in code.waves() if n == SIZE)


def options(p):
    code.queue.args(p)
    p.add_argument("--prior", type=Path, default=code.OUT)
    p.add_argument("--periods", type=Path, default=state.OUTPUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)


def sources(a, name):
    ev.check(name in MODELS, "Unknown weight profile")
    refs = code.fidelity.reference(a, name)
    d = ev.read(a.prior / (name + ".json"))
    code.audit(d, name, refs, a.git)
    if name == code.fidelity.EXACT:
        original = ev.read(a.prior / "reference.json")
        code.audit(original, code.fidelity.REF, refs, a.git)
        code.compare(d, original)
    v = ev.read(a.periods / "result.json")
    ev.check(
        state.audit(v, a.inputs, a.git)["selected"] == ORDER[1],
        "Wrong initial state sweep",
    )
    return refs, d, v["verified"]


def setup(arm, key):
    ev.check(
        key in ORDER and arm["policy"] == key and state.valid(arm["setup_ns"]),
        "Wrong graph",
    )
    base = key == state.BASE
    expected = 0 if base else 4 + 30 * 3 * SIZE * 32 * 260 * 4
    calls = {} if base else {"batch_delta16": 30}
    ev.check(
        arm["delta_grid"] == calls and arm["extra_bytes"] == expected,
        "Wrong DeltaNet graph",
    )


def proof(record, gold):
    ev.check(
        len(gold) == SIZE and record["results"] == gold, "Changed IDs, logits or cache"
    )
    ev.check(
        record["schedule"] == [[i, 0, r["tokens"] - 1] for i, r in enumerate(gold)],
        "Wrong slot lifecycle",
    )


def timings(runs, gold, *, order=ORDER):
    ev.check(
        [r["policy"] for r in runs] == list(order) and len(gold) == 3, "Expected ABBA"
    )
    durations = []
    for run in runs:
        for rows, t in zip(gold, run["waves"], strict=True):
            code.times(t, rows)
        durations.append(sum(t["ns"] for t in run["waves"]))
    tokens = sum(v["tokens"] for group in gold for v in group)
    result = {
        "tokens": tokens,
        "logits": tokens * ev.V,
        "passes_ns": durations,
        "policies": {},
    }
    for key in order[:2]:
        waves = [w for run in runs if run["policy"] == key for w in run["waves"]]
        result["policies"][key] = {
            "tps": 2e9 * tokens / sum(w["ns"] for w in waves),
            "first_ms": median(w["events"][0]["first_ns"] for w in waves) / 1e6,
        }
    result["speedup"] = (durations[0] + durations[3]) / (durations[1] + durations[2])
    result["pairs"] = [durations[0] / durations[1], durations[3] / durations[2]]
    return result


def audit(d, profile, inputs, git, *, order=ORDER, files=SOURCES, inspect=setup):
    refs, prior, selected = inputs
    retrieval_check.provenance(d, refs[0], files, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile == prior["profile"]
        and d["prior"] == prior["verified"]
        and d["sweep"] == selected
        and d["traces"] == prior["control"]
        and d["settings"] == code.settings(profile)
        and d["limit"] == code.LIMIT
        and d["group"] == SIZE
        and d["width"] == SIZE
        and d["checkpoint"] == refs[3]
        and d["greedy"] is True
        and d["draft"] is False
        and state.valid(d["peak"])
        and set(d["arms"]) == set(order)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Different model, policy or evaluation",
    )
    groups = [prior["serial"][s] for s in WAVES]
    for key, arm in d["arms"].items():
        inspect(arm, key)
        for rec, rows in zip(arm["proofs"], groups, strict=True):
            proof(rec, rows)
    return timings(d["runs"], groups, order=order)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = {}
    for name in MODELS:
        out[name] = audit(
            ev.read(a.folder / (name + ".json")), name, sources(a, name), a.git
        )
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Stale code-state comparison")
    print("Verified full DeltaNet updates and every fourth update in three models")
