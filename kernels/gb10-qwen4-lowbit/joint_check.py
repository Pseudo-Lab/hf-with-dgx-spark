"""Check two ordered QKV and gate configurations on identical groups of requests."""

import argparse
import json
from pathlib import Path

import batch_check as batch
import evidence as ev
import expert_check as experts

OUT = ev.OUT.parent / "batch-joint"
SOURCES = batch.SOURCES | {
    "joint_batch.py",
    "joint_check.py",
    "expert_run.py",
    "expert_check.py",
}
ORDER = "ABBA"
WIDTHS = (12, 16)
PER_PASS = 2 * batch.N


def groups(epoch, width):
    # Same 24 prompts appear twice, each with its own cache allocation.
    # 48 divides by both 12 and 16. No batch repeats a prompt within itself.
    ev.check(type(width) is int and width in WIDTHS, "Unexpected group width")
    items = batch.order(epoch) * 2
    return [items[j : j + width] for j in range(0, len(items), width)]


def layout(run, i, base, unchanged):
    active = ORDER[i] == "B"
    ev.check(
        type(run["run"]) is int
        and run["run"] == i
        and run["method"] == ORDER[i]
        and run["prefill_bytes"] == experts.greedy.RESIDENT
        and run["head_bytes"] == experts.GROUPED_INDEX
        and run["draft"] is False
        and run["capacity"] == 2048,
        "Wrong projection configuration",
    )
    experts.check_qkv(run["qkv"], active)
    experts.check_gates("C" if active else "A", run["gate_kv"])
    storage = experts.footprint(True, base["model_bytes"])
    storage["total"] += run["qkv"]["bytes"] - unchanged["bytes"]
    ev.check(
        run["storage"] == storage
        and run["peak_bytes"] > storage["total"]
        and type(run["peak_bytes"]) is int
        and ev.finite(run["capture_s"])
        and run["capture_s"] > 0
        and set(run["results"]) == {str(w) for w in WIDTHS},
        "Unexpected expert storage, peak, capture time or width",
    )


def validate(data, native, original, prior, questions, answers, *, git):
    cells = batch.audit_native(native, original, questions, git)
    batch.header(data, prior, git, sources=SOURCES)
    ev.check(
        data["profile"] == prior["profile"] == "lossless-plus"
        and original["profile"] == "reference"
        and data["weights"] == prior["weights"]
        and data["reference_sha256"] == native["verified"]
        and len(data["runs"]) == len(ORDER),
        "Wrong model, reference or trial count",
    )
    baseline = data["runs"][0]["qkv"]
    fixed = native["fixed"]
    target = ev.fingerprint(fixed * 2)
    natural = ev.fingerprint(answers)
    grouped = {}
    for i, run in enumerate(data["runs"]):
        layout(run, i, prior, baseline)
        reciprocal = data["runs"][-1 - i]
        ev.check(
            run["qkv"] == reciprocal["qkv"] and run["gate_kv"] == reciprocal["gate_kv"],
            "Changed weight layout within configuration",
        )
        for width in WIDTHS:
            case = run["results"][str(width)]
            ev.check(
                case["full"] == target
                and case["natural"] == natural
                and case["guards"] == 6
                and case["screened"] == PER_PASS * (batch.COUNT - 1)
                and ev.finite(case["setup_s"])
                and case["setup_s"] > 0,
                "Missing outputs, cache, natural answers, screening or guards",
            )
            rows = case["timed"]
            batch.validate_groups(rows, fixed, groups(i // 2, width))
            grouped.setdefault((width, run["method"]), []).append(rows)
    result = {}
    for width in WIDTHS:
        metrics = {}
        for tag in "AB":
            first, second = grouped[(width, tag)]
            metrics[tag] = {
                "passes": [
                    batch.rates(rows, width, requests=PER_PASS)
                    for rows in (first, second)
                ],
                "total": batch.rates(first + second, width, requests=PER_PASS * 2),
            }
        for field in ("wall_tok_s", "decode_tok_s"):
            metrics[field + "_ratio"] = (
                metrics["B"]["total"][field] / metrics["A"]["total"][field]
            )
        result[str(width)] = metrics
    requests = PER_PASS * len(WIDTHS) * len(ORDER)
    return {
        "widths": result,
        "fixed_proof_requests": requests,
        "natural_proof_requests": requests,
        "timed_requests": requests,
        "decoded_positions": requests * (batch.COUNT - 1),
        "fixed_logits": requests * batch.COUNT * ev.V,
        "natural_logits": sum(t["tokens"] for t in answers)
        * ev.V
        * requests
        // batch.N,
        "state_elements": cells * requests // batch.N,
    }


def references(records, source, *, git):
    baseline, questions, answers = batch.controls(records)
    prior = ev.read(records / "lossless-plus.json")
    ev.validate(prior, baseline)
    native = ev.read(source / "reference.json")
    batch.audit_native(native, baseline, questions, git)
    return native, baseline, prior, questions, answers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--reference", type=Path, default=batch.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    summary = validate(
        ev.read(a.folder / "runs.json"),
        *references(a.records, a.reference, git=a.git),
        git=a.git,
    )
    path = a.folder / "summary.json"
    data = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    if a.write:
        path.write_text(data)
    ev.check(path.read_text() == data, "Stale joint batch summary")
    print(data, end="")
