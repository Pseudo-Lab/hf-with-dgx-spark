"""Verify full Qwen4 exactness within each exception policy and score quality."""

import argparse
import json
import math
from pathlib import Path

import budgets
import evidence as ev
import holdout
import pair_model_check as base
import weight_repair_check as screen

ROOT = ev.OUT.parent / "repair-model"
LIMITS = (320, 2048)
ORDER = {
    "literal": ("literal",),
    "table": ("control", "general", "patched", "patched", "general", "control"),
}
EXTRA = base.extra("cross128") | {
    "repair_model_run.py",
    "repair_model_check.py",
    *screen.SOURCES,
}
BYTES = base.size("packed3", scheme="cross128")


def references(inputs, *, git):
    ref = base.references(inputs, git, 3, scheme="cross128")
    data = ev.read(inputs / "weight-repair/result.json")
    screen.audit(data, ref[0][4], git=git)
    return ref, data


def storage(limit):
    ev.check(type(limit) is int and limit in LIMITS, "Unknown exception capacity")
    live = BYTES + 40 * 256 * 2 * limit * 16
    saved = live if limit == 320 else screen.storage("3", 14)["payload"]
    return {
        "payload": saved,
        "resident": live,
        "bits": 8 * saved / budgets.PARAMETERS,
        "resident_bits": 8 * live / budgets.PARAMETERS,
    }


def projection(row, limit):
    name = row["mode"]
    if name == "literal":
        single = ["literal_up", "literal_down"] * 40
        grouped = {
            k: base.prompt.stamp(single * ((v[0] + 127) // 128))
            for k, v in ev.CASES.items()
        }
    else:
        ev.check(name in ("general", "patched", "control"), "Unexpected route")
        if name in ("general", "patched"):
            root = f"sign128_31_fix{limit}"
            token = root + ("_token" if name == "patched" else "")
            single = [token + "_up", token + "_down"] * 40
            multi = ["lane_jobs", root + "_batch_up", root + "_batch_down"] * 40
        else:
            single = base.calls(
                "packed3", grouped=False, scheme="cross128", route="down"
            )
            multi = base.calls("packed3", grouped=True, scheme="cross128")
        grouped = {k: base.prompt.stamp(multi) for k in ev.CASES}
    ev.check(
        row["decode"] == base.prompt.stamp(single) and row["prefill"] == grouped,
        "Unexpected projection dispatch",
    )


def conversion(d, inputs, *, git, preflight=False):
    (refs, controls), cpu = inputs
    limit = d["limit"]
    size = storage(limit)
    role = d["role"]
    ev.check(
        role in ORDER
        and d["screening"] == cpu["verified"]
        and d["controls"] == {k: v["verified"] for k, v in controls.items()},
        "Different model, controls or screening sample",
    )
    options = {
        "expected_sample": base.item(refs[4], 3, "cross128")["words"],
        "compact_only": True,
        "sign128": True,
    }
    if preflight:
        out = base.lane.matrices(d, refs[-1], **options)
    else:
        out = base.lane.checks(d, refs, git, 3, base.SOURCES | EXTRA, **options)
    rows = d["overrides"]
    ev.check(len(rows) == 80, "Missing corrected weights")
    for i, row in enumerate(rows):
        side, m, k = screen.GEOMETRY[i % 2]
        ref = cpu["sets"]["3"][i]
        n = 256 * m * k
        ev.check(
            row["layer"] == i // 2
            and row["side"] == side
            and row["sample_words"] == ref["words"]
            and base.lane.base.prefix.positive(row["ns"]),
            "Different source, assignment or projection",
        )
        for key in ("sample", "restored"):
            ev.sha(row[key])
        if limit == 2048:
            ev.check(
                row["sample"] == ref["steps"][-1]["pages"]["sha256"],
                "Changed CPU page result",
            )
        if role == "literal":
            # 23 u32 words per 64 weights and optional 64-byte exponent records.
            rest = row["resident"] - n // 64 * 92
            ev.check(
                type(rest) is int
                and 0 <= rest <= n
                and rest % 64 == 0
                and "marked" not in row,
                "Wrong exponent size",
            )
            continue
        ev.check(
            row["resident"] == n * 31 // 64 + 256 * limit * 16 + 2048
            and type(row["most"]) is type(row["collisions"]) is int
            and 0 <= row["most"] <= limit
            and row["most"] <= row["collisions"] <= 256 * row["most"],
            "Wrong device size or marker counts",
        )
        for key in ("weights", "marked"):
            ev.sha(row[key])
        if limit == 2048:
            ev.sha(row["pages"])
            ev.check(
                row["page_bytes"] == 256 * 14 * ((m + k) // 8 + 2)
                and row["page_sample"] == ref["steps"][-1]["pages"]["side"],
                "Changed page bytes",
            )
        else:
            ev.check(
                "pages" not in row and "page_bytes" not in row,
                "Unexpected page records",
            )
        a, b = row["loss"]
        x, y = row["peak"]
        c, e = row["exact"]
        ev.check(
            0 < b < a
            and 0 < y <= x <= 16
            and type(c) is type(e) is int
            and 0 <= c < e <= n
            and a <= n * x * x
            and b <= n * y * y,
            "Invalid error totals",
        )
    ev.check(
        len({v["restored"] for v in rows}) == 80
        and sum(v["ns"] for v in rows) < d["prepare_ns"],
        "Duplicate projection or impossible duration",
    )
    live = base.lane.base.widths.FIXED + sum(row["resident"] for row in rows)
    out["live"] = live
    out["all_weights"] = ev.fingerprint([r["restored"] for r in rows])
    if role == "table":
        ev.check(live == size["resident"] and size["bits"] <= 4, "Storage discrepancy")
        if limit == 2048:
            ev.check(
                sum(v["page_bytes"] for v in rows) + BYTES == size["payload"],
                "Incorrect compressed size",
            )
        loss = [math.fsum(v["loss"][j] for v in rows) for j in range(2)]
        out.update(
            {
                "loss": loss,
                "gain": 100 * (1 - loss[1] / loss[0]),
                "max": [max(v["peak"][j] for v in rows) for j in range(2)],
                "exact": [sum(v["exact"][j] for v in rows) for j in range(2)],
                "collisions": sum(v["collisions"] for v in rows),
                "max_collisions": max(v["most"] for v in rows),
            }
        )
    return out


def audit(d, inputs, *, git):
    (refs, _), _ = inputs
    limit, role = d["limit"], d["role"]
    stats = conversion(d, inputs, git=git)
    ev.check(
        d["peak"] >= stats["live"]
        and [p["mode"] for p in d["passes"]] == list(ORDER[role]),
        "Unexpected peak or worker order",
    )
    seen = {}
    proof = None
    for entry in d["passes"]:
        name = entry["mode"]
        projection(entry, limit)
        traces = entry["traces"]
        ev.check(
            entry["bytes"] == (BYTES if name == "control" else stats["live"])
            and traces.keys() == ev.CASES.keys()
            and traces
            == seen.setdefault("patched" if name == "general" else name, traces)
            and len(entry["runs"]) == 2 * base.prompt.REPS,
            "Changed run",
        )
        for k, t in traces.items():
            ev.trace(t, k)
        for j in range(0, len(entry["runs"]), 2):
            base.lane.base.timing(entry["runs"][j : j + 2], traces)
        if name in ("literal", "patched") and proof is None:
            ev.check(
                base.lane.base.prefix.positive(entry["validation_ns"]),
                "Missing validation",
            )
            proof = entry["answers"]
        else:
            ev.check(
                "answers" not in entry and "validation_ns" not in entry,
                "Unexpected proof",
            )
    quality = base.lane.base.quality(proof, base.panel.INDICES, *refs[1:3])
    grades = holdout.validate(
        {
            "results": [r["result"] for r in proof],
            "profile": f"repair{limit}",
            "revision": d["revision"],
            "protocol": refs[1]["protocol"],
        },
        refs[1],
    )
    return {
        "format": stats,
        "quality": quality,
        "panel": grades,
        "fp32": quality["tokens"] * ev.V,
        "cache": sum(
            ev.cache_size(x["cache"], x["prompt"] + x["result"]["length"] - 1)
            for x in proof
        ),
        "answer_ledger": ev.fingerprint(proof),
        "peak": d["peak"],
    }


def signature(d):
    return [
        [v["input"], v["canonical"], v["stores"]["packed3"]["sha256"]]
        for v in d["matrices"]
    ]


def compare(x, y):
    for a, b in zip(x, y, strict=True):
        ev.check(
            a["ids_sha256"] == b["ids_sha256"]
            and (
                a["output_sha256"] != b["output_sha256"] or a["correct"] == b["correct"]
            )
            and (a["logits_sha256"] != b["logits_sha256"] or a == b),
            "Changed grading for identical outputs",
        )


def summary(folder, inputs, *, git):
    refs = references(inputs, git=git)
    control = ev.read(inputs / "cross128-model/model3.json")
    base.audit(control, refs[0], git, 3, scheme="cross128")
    anchor = control["passes"][1]
    results = [r["result"] for r in anchor["answers"]]
    output = {"control": control["verified"], "studies": {}}
    builds = set()
    prior = {"unchanged": {"results": results}, "bf16": refs[0][0][1]}
    for limit in LIMITS:
        d = ev.read(folder / f"table-{limit}.json")
        ref = ev.read(folder / f"literal-{limit}.json")
        for record, role in ((d, "table"), (ref, "literal")):
            ev.check(
                record["role"] == role
                and record["limit"] == limit
                and signature(record) == signature(control),
                "Changed inputs, controls or roles",
            )
            builds.add(ev.fingerprint([record["build"], record["sources"]]))
        checked = audit(d, refs, git=git)
        independent = audit(ref, refs, git=git)
        a = d["passes"][2]
        b = ref["passes"][0]
        ev.check(
            all(
                p["traces"] == anchor["traces"]
                for p in d["passes"]
                if p["mode"] == "control"
            ),
            "Unmodified table no longer agrees with the full control",
        )
        ev.check(
            a["traces"] == b["traces"]
            and a["answers"] == b["answers"]
            and checked["format"]["all_weights"]
            == independent["format"]["all_weights"],
            "Changed BF16 weights, outputs, logits or final cache",
        )
        after = [r["result"] for r in a["answers"]]
        for record in prior.values():
            compare(after, record["results"])
        output["studies"][str(limit)] = {
            **checked,
            "oracle": {
                "peak": ref["peak"],
                "live": independent["format"]["live"],
                "rates": base.prompt.metrics(b["runs"]),
            },
            "size": storage(limit),
            "dispatch": base.prompt.summary(
                d, stream=True, arms_order=("general", "patched")
            ),
            "contrasts": base.panel.contrasts(prior, after, controls=tuple(prior)),
            **base.prompt.summary(d, stream=True, arms_order=("control", "patched")),
        }
        prior["inline"] = {"results": after}
    ev.check(len(builds) == 1, "Mixing implementations")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    data = summary(a.folder, a.inputs, git=a.git)
    target = a.folder / "summary.json"
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        target.write_text(text)
    ev.check(text == target.read_text(), "Stale repair study")
    for name, study in data["studies"].items():
        print(name, study["quality"]["bf16"], study["rates"]["patched"]["both"])
