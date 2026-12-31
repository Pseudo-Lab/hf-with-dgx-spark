"""Audit cyclic W3 pair refitting against the fixed-symbol W3 control."""

import math

import budgets
import evidence as ev
import parity_inventory as inv

OUT = ev.OUT.parent / "w3-refit"
BEFORE = inv.BASE
AFTER = "refit-w3"


def refit(data, before):
    ref = data["refit"]
    rows = ref["rows"]
    expected = [(i, p) for i in range(40) for p in inv.PARTS]
    ev.check(
        set(ref) == {"source", "rows", "verified"}
        and data["stripped"] == before["stripped"]
        and ref["source"] == before["stripped"]["source"]
        and ref["verified"] == ev.fingerprint(rows)
        and [(r["layer"], r["part"]) for r in rows] == expected,
        "Unmatched W3 path or incomplete refit",
    )
    metrics = ("plain", "weighted")
    ratios = {f"max_{k}_ratio" for k in metrics}
    errors = {f"{k}_{when}" for k in metrics for when in ("before", "after")}
    sizes = (
        "scale",
        "column",
        "bias",
        "values_changed",
        "violations",
        "weighted_improved",
        "plain_improved",
    )
    for r in rows:
        m, k = inv.PARTS[r["part"]]
        bounds = {
            "scale": 256 * m * k // 128,
            "column": 256 * k,
            "bias": 2048,
            "values_changed": 256 * m * k,
            "violations": 0,
            "weighted_improved": 256,
            "plain_improved": 256,
        }
        ev.check(
            set(r) == {"layer", "part", "seconds", *ratios, *errors, *bounds}
            and type(r["layer"]) is int
            and all(type(r[q]) is int and 0 <= r[q] <= n for q, n in bounds.items())
            and all(ev.finite(r[q]) and r[q] > 0 for q in (*errors, "seconds", *ratios))
            and all(r[q] <= 1 for q in ratios)
            and (r["values_changed"] > 0) == (r["weighted_improved"] > 0)
            and (r["values_changed"] > 0)
            == any(r[q] for q in ("scale", "column", "bias")),
            "Invalid W3 projection data",
        )
        for name in metrics:
            n = r[name + "_improved"]
            maximum = r["max_" + name + "_ratio"]
            old, new = r[name + "_before"], r[name + "_after"]
            ev.check(
                n <= r["values_changed"]
                and new <= old
                and (n > 0) == (new < old)
                and (maximum < 1) == (n == 256)
                and new / old <= maximum + 1e-12,
                "W3 expert audit failed",
            )

    def total(block):
        result = {
            name: math.fsum(r[name] for r in block) for name in (*errors, "seconds")
        }
        result.update({name: sum(r[name] for r in block) for name in sizes})
        result.update({name: max(r[name] for r in block) for name in ratios})
        result["experts"] = len(block) * 256
        for name in metrics:
            result[name + "_delta_pct"] = 100 * (
                result[name + "_after"] / result[name + "_before"] - 1
            )
        return result

    out = {p: total([r for r in rows if r["part"] == p]) for p in inv.PARTS}
    out["all"] = total(rows)
    ev.check(out["all"]["weighted_improved"] > 0, "No W3 pair fit")
    return out


def scan(private, records):
    result = {}
    baseline = None
    for name in (BEFORE, AFTER):
        meta, tensors, sha, head = inv.inspect_file(private / (name + ".safetensors"))
        shared, _ = inv.separate(tensors, False)
        updated = {kind: {} for kind in ("scale", "column", "bias")}
        for i in range(40):
            for part in inv.PARTS:
                for kind, group in updated.items():
                    key = f"{inv.ROOT}{i}.mlp.experts.{part}.{kind}"
                    group[key] = shared.pop(key)
        if baseline is None:
            baseline = meta, shared
        ev.check(
            baseline == (meta, shared), "Different W3 path, layers, PLE or metadata"
        )
        result[name] = {
            "sha256": sha,
            "header": head,
            "bytes": head + sum(t[2] for t in tensors.values()),
            "groups": inv.groups(shared),
            **{k: ev.fingerprint(v) for k, v in updated.items()},
        }
    result["verified"] = ev.fingerprint(result)
    validate(result, records)
    return result


def validate(data, records):
    first, second = data[BEFORE], data[AFTER]
    kinds = ("scale", "column", "bias")
    ev.check(
        set(data) == {BEFORE, AFTER, "verified"}
        and data["verified"] == ev.fingerprint({BEFORE: first, AFTER: second})
        and first["groups"] == second["groups"]
        and first["sha256"] != second["sha256"],
        "Changed W3 paths or unrelated weights",
    )
    storage = budgets.parity_storage(3, 0, 0)
    shared = {
        "routed": storage["expert_codes_bytes"],
        "ple": storage["ple_bytes"],
        "other": storage["packed_linear_bytes"] + storage["other_bytes"] + 280,
    }
    totals = refit(records[AFTER], records[BEFORE])["all"]
    for k in kinds:
        ev.check((first[k] != second[k]) == (totals[k] > 0), "Wrong W3 metadata change")
    for key in (BEFORE, AFTER):
        file, record = data[key], records[key]
        for field in ("sha256", *kinds):
            ev.sha(file[field])
        ev.check(
            set(file) == {"sha256", "bytes", "header", "groups", *kinds}
            and file["bytes"] == record["cache"]["bytes"]
            and file["sha256"] == record["cache"]["sha256"]
            and type(file["header"]) is int
            and 8 < file["header"] <= 4 * 2**20 + 8
            and file["bytes"] - file["header"]
            == record["model_bytes"]
            == sum(shared.values()) + storage["expert_metadata_bytes"]
            and file["groups"].keys() == shared.keys(),
            "Unexpected W3 payload",
        )
        for part, (n, size, sha) in file["groups"].items():
            ev.sha(sha)
            ev.check(
                type(n) is int
                and n > 0
                and size == shared[part]
                and (part != "routed" or n == 160),
                "Changed W3 layout",
            )
