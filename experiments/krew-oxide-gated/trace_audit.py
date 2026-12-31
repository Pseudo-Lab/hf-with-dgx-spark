"""Check model and same-input RMSNorm comparisons with only Python's stdlib."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import community_audit as evidence
import community_trace as trace

probe = trace.probe
require = trace.require
REFERENCE = probe.DEFAULT.parent / "lowbit/reference.json"
PROBE_COMMIT = "80323a50e99634b5566ab2cd2e2904069f47a9b0"
MODEL_COMMIT = "73f074246424eec8ecfdc4425d1fa8a95cfceb5d"


def source(path, commit, git):
    name = path.resolve().relative_to(probe.ROOT)
    data = (
        subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=probe.ROOT)
        if git
        else path.read_bytes()
    )
    return hashlib.sha256(data).hexdigest()


def indexed(items):
    return all(type(x) is int for x in items)


def validate_counts(d, rows):
    require(
        set(d) == set(trace.FIELDS)
        and indexed(d.values())
        and all(v >= 0 for v in d.values()),
        "Missing or invalid marginal",
    )
    require(
        d["rows"] == rows
        and d["torch_vs_four"] <= rows
        and d["ordinary_vs_eight"] <= rows
        and d["rstd"] <= rows
        and (d["rstd"] == 0) == (d["ulp_max"] == 0)
        and d["gated"] <= d["weighted"] <= d["normalized"] <= d["rstd"] * trace.WIDTH,
        "Invalid rounding counts",
    )
    require(
        all(
            d[k] == 0
            for k in (
                "recreated_weighted",
                "recreated_gated",
                "ordered",
                "torch_vs_target",
                "outside_changed_rows",
            )
        ),
        "Different target, unexplained error or ordered mismatch",
    )


def marginal(records):
    return trace.summarize([[item[k] for k in trace.FIELDS] for item in records])


def model_counts(d, prompt):
    layers = 30
    tokens = prompt + trace.STEPS - 1
    require(
        d["calls"] == layers * trace.STEPS and len(d["per_layer"]) == layers,
        "Missing gate calls",
    )
    validate_counts(d["total"], layers * trace.HEADS * tokens)
    validate_counts(d["prefill"], layers * trace.HEADS * prompt)
    validate_counts(d["decode"], layers * trace.HEADS * (trace.STEPS - 1))
    per = [0] * layers
    first = 0
    last = -1
    for step, layer, n in d["gated_by_call"]:
        index = step * layers + layer
        require(
            indexed([step, layer, n])
            and 0 <= step < trace.STEPS
            and 0 <= layer < layers
            and 0 < n <= (prompt if not step else 1) * trace.WIDTH * trace.HEADS
            and index > last,
            "Invalid call index or count",
        )
        last = index
        if not step:
            first += n
        per[layer] += n
    for layer, expected in zip(d["per_layer"], per, strict=True):
        validate_counts(layer, tokens * trace.HEADS)
        require(layer["gated"] == expected, "Bad layer comparison")
    require(
        d["total"] == marginal([d["prefill"], d["decode"]]) == marginal(d["per_layer"])
        and d["prefill"]["gated"] == first,
        "Layer and time counts disagree",
    )


def digest(v):
    return re.fullmatch("[0-9a-f]{64}", v) is not None


def check_trial(row, truth, ordered):
    t = row["trace"]
    require(
        row["calls"] == 30 * trace.STEPS
        and t["shape"] == truth["shape"] == [128, 248320]
        and t["dtype"] == truth["dtype"] == "torch.float32"
        and set(t) == set(truth),
        "Wrong model output shape",
    )
    if ordered:
        require(t == truth, "Ordered path changed a full-model output")
    require(set(t["cache"]) == set(truth["cache"]), "Changed cache layout")
    for key, item in t["cache"].items():
        require(
            digest(item["sha256"])
            and {**item, "sha256": truth["cache"][key]["sha256"]}
            == truth["cache"][key],
            "Different state layout",
        )
    require(
        digest(t["raw_sha256"])
        and digest(t["scores_sha256"])
        and len(t["output"]) == trace.STEPS
        and indexed(t["output"])
        and all(0 <= x < 248320 for x in t["output"]),
        "Invalid ID or logit stamp",
    )
    changes = [
        i
        for i, (u, v) in enumerate(zip(t["output"], truth["output"], strict=True))
        if u != v
    ]
    end = changes[0] + 1 if changes else trace.STEPS
    diff = row["changed_logits_by_step"]
    require(
        len(diff) == trace.STEPS
        and indexed(diff)
        and all(0 <= x <= 248320 for x in diff)
        and (sum(diff) == 0) == (t["raw_sha256"] == truth["raw_sha256"])
        and all(diff[i] > 0 for i in changes),
        "Inconsistent logit differences",
    )
    require(
        row["changed_ids"] == changes
        and row["same_input_steps"] == end
        and row["changed_logits_same_input"] == sum(diff[:end])
        and row["changed_cache"]
        == [k for k, v in truth["cache"].items() if v != t["cache"][k]],
        "Invalid prefix or cache summary",
    )
    if not sum(diff):
        require(t["scores_sha256"] == truth["scores_sha256"], "Changed scores")


def compare(row, reference, model):
    require(
        row["original"] == trace.stamp(reference) and row["prompt"] == model,
        "Unexpected reference",
    )
    model_counts(row["counts"], model)
    check_trial(row["ordered"], reference, True)
    check_trial(row["ordinary"], reference, False)
    d = row["counts"]
    o = row["ordinary"]
    if not d["total"]["gated"]:
        require(
            o["trace"] == reference,
            "Unexpected propagation without a changed activation",
        )
    else:
        first = d["gated_by_call"][0][0]
        require(
            not any(o["changed_logits_by_step"][:first]), "Logit changed before a gate"
        )
    return {
        **d["total"],
        "prefill_changes": d["prefill"]["gated"],
        "decode_changes": d["decode"]["gated"],
        "logits_at_equal_prefix": o["changed_logits_same_input"],
        "equal_prefix_steps": o["same_input_steps"],
        "changed_ids": len(o["changed_ids"]),
        "changed_cache": o["changed_cache"],
    }


def audit(folder, git):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    evidence.audit(folder, git)
    data = read("trace")
    build = read("new")
    model = read("model")["model"]
    evidence.check_metadata(data, True, build["sources"])
    require(
        data["files"] == build["files"]
        and data["probe"] == source(Path(trace.__file__), PROBE_COMMIT, git),
        "Changed library or observer",
    )
    trials = data["synthetic"]
    require(
        [r["case"] for r in trials] == build["operator"]["samples"],
        "Different control samples",
    )
    for r in trials:
        validate_counts(r["counts"], r["case"]["rows"])
        require(r["case"]["mismatches"] == r["counts"]["gated"], "Different operator")
    m = data["model"]
    runner = probe.ROOT / "kernels/gb10-qwen4-lowbit/record.py"
    require(
        all(
            m[k] == model[k]
            for k in ("model", "model_revision", "kernels", "torch", "gpu")
        )
        and m["reference"] == probe.digest(REFERENCE)
        and m["runner"] == source(runner, MODEL_COMMIT, git),
        "Different reference or model",
    )
    originals = json.loads(REFERENCE.read_text())["traces"]
    require(
        set(m["cases"]) == set(originals) == {"short", "code"}, "Incomplete validation"
    )
    return {
        "synthetic": marginal([r["counts"] for r in trials]),
        **{
            name: compare(m["cases"][name], originals[name], size)
            for name, size in (("short", 49), ("code", 847))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=probe.DEFAULT)
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.git), indent=2))
