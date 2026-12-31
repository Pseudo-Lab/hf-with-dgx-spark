"""Recompute the whole-model W3 or H16 refinement report from public measurements."""

import argparse
import json
import math
from pathlib import Path

import budgets
import evidence as ev
import final_summary
import parity_holdout_check as held
import parity_inventory as inv
import parity_model_check as model
import plans
import quant_compare as qc
import summarize

OUT = ev.OUT.parent / "h16-refit"
BEFORE = inv.CODED
AFTER = "polish-h16"
PAIRS = tuple((k, AFTER) for k in (BEFORE, "reference", "channel-4", "coupled-4"))


def refit(data, before):
    ref = data["refit"]
    rows = ref["rows"]
    expected = [(i, p) for i in range(40) for p in inv.PARTS]
    ev.sha(ref["source"])
    ev.check(
        set(ref) == {"rows", "source", "verified"}
        and ref["source"] == before["cache"]["sha256"]
        and ev.fingerprint(rows) == ref["verified"]
        and [(r["layer"], r["part"]) for r in rows] == expected,
        "Different conversion or incomplete refit",
    )
    errors = ("weighted_before", "plain_before", "weighted_after", "plain_after")
    ints = (
        "panels",
        "values_changed",
        "weighted_improved",
        "plain_improved",
        "scale",
        "gain",
        "signs",
        "violations",
    )
    for r in rows:
        m, k = inv.PARTS[r["part"]]
        n = 256 * m * k // 128
        c = r["weighted_improved"]
        counts = [r[k] for k in ("scale", "gain", "signs")]
        ev.check(
            set(r) == {"layer", "part", "seconds", *ints, *errors}
            and all(type(r[k]) is int and r[k] >= 0 for k in ints)
            and all(ev.finite(r[k]) and r[k] > 0 for k in (*errors, "seconds"))
            and r["violations"] == 0
            and r["panels"] == n
            and 0 <= r["plain_improved"] <= c <= n
            and c <= r["values_changed"] <= 128 * c
            and max(counts) <= c <= sum(counts)
            and r["weighted_before"] >= r["weighted_after"]
            and r["plain_before"] >= r["plain_after"]
            and (r["weighted_before"] > r["weighted_after"]) == bool(c)
            and (r["plain_before"] > r["plain_after"]) == bool(r["plain_improved"]),
            "Invalid H16 panel changes",
        )

    def total(block):
        sums = {k: sum(r[k] for r in block) for k in ints}
        sums.update({k: math.fsum(r[k] for r in block) for k in (*errors, "seconds")})
        for k in ("weighted", "plain"):
            sums[k + "_delta_pct"] = 100 * (
                sums[k + "_after"] / sums[k + "_before"] - 1
            )
        return sums

    result = {p: total([r for r in rows if r["part"] == p]) for p in inv.PARTS}
    result["all"] = total(rows)
    ev.check(result["all"]["panels"] * 128 == budgets.EXPERTS, "Incomplete coverage")
    return result


def split(entries):
    shared, residuals = inv.separate(entries, True)
    scales = {}
    for i in range(40):
        for part in inv.PARTS:
            key = f"{inv.ROOT}{i}.mlp.experts.{part}.scale"
            scales[key] = shared.pop(key)
    return shared, scales, residuals


def scan(private, records):
    baseline = None
    result = {}
    for name in (BEFORE, AFTER):
        meta, tensors, sha, head = inv.inspect_file(private / (name + ".safetensors"))
        shared, scales, codes = split(tensors)
        if baseline is None:
            baseline = meta, shared
        ev.check(baseline == (meta, shared), "Changed other weights or metadata")
        result[name] = {
            "sha256": sha,
            "header": head,
            "bytes": head + sum(v[2] for v in tensors.values()),
            "groups": inv.groups(shared),
            "scales": ev.fingerprint(scales),
            "codes": ev.fingerprint(codes),
        }
    result["verified"] = ev.fingerprint(result)
    validate(result, records)
    return result


def validate(data, records):
    first, second = data[BEFORE], data[AFTER]
    ev.check(
        set(data) == {BEFORE, AFTER, "verified"}
        and data["verified"] == ev.fingerprint({BEFORE: first, AFTER: second})
        and first["groups"] == second["groups"]
        and first["sha256"] != second["sha256"]
        and first["scales"] != second["scales"]
        and first["codes"] != second["codes"],
        "Different retained tensors or unchanged refinement",
    )
    storage = budgets.parity_storage(3, 0, 0)
    shared = {
        "routed": storage["expert_codes_bytes"]
        + storage["expert_metadata_bytes"]
        - 2 * budgets.EXPERTS // 128,
        "ple": storage["ple_bytes"],
        "other": storage["packed_linear_bytes"] + storage["other_bytes"] + 280,
    }
    for key in (BEFORE, AFTER):
        file, record = data[key], records[key]
        for k in ("sha256", "scales", "codes"):
            ev.sha(file[k])
        ev.check(
            set(file) == {"sha256", "bytes", "header", "groups", "scales", "codes"}
            and file["bytes"] == record["cache"]["bytes"]
            and file["sha256"] == record["cache"]["sha256"]
            and type(file["header"]) is int
            and 8 < file["header"] <= 4 * 2**20 + 8
            and file["bytes"] - file["header"]
            == record["model_bytes"]
            == sum(shared.values()) + 14 * budgets.EXPERTS // 128
            and set(file["groups"]) == set(shared),
            "Incorrect payload layout",
        )
        for part, (n, size, sha) in file["groups"].items():
            ev.sha(sha)
            ev.check(
                type(n) is int
                and n > 0
                and size == shared[part]
                and (part != "routed" or n == 320),
                "Wrong number of retained tensors",
            )


def experiment(folder, records, previous, *, git, private=None, write=False, w3=False):
    if w3:
        import w3_refit_check as module

        before, after = module.BEFORE, module.AFTER
        read_file, verify_file, check_refit = module.scan, module.validate, module.refit
    else:
        before, after = BEFORE, AFTER
        read_file, verify_file, check_refit = scan, validate, refit
    models, stats, outputs, raw, baseline = model.checked_profiles(
        previous, records, git
    )
    inv.validate(ev.read(previous / "payload.json"), models)
    a = models[before]
    b = ev.read(folder / (after + ".json"))
    answers = ev.read(folder / (after + "-answers.json"))
    natural = ev.read(records / "lossless-plus-answers.json")
    ev.check(
        b["profile"] == after
        and (b["options"], b["storage"]) == plans.layout(after, records)
        and b["weights"] == a["weights"]
        and b["interleaved"] == a["interleaved"]
        and a["model_bytes"] == b["model_bytes"],
        "Unmatched refit study",
    )
    summarize.sources(b, git)
    summarize.sources(answers, git, answers=True)
    m = ev.validate(b, raw)
    m.update(summarize.compare(m, ev.validate(raw, raw), b, raw))
    m["quality"]["leading"] = ev.continuations(answers, b, natural)
    models[after], stats[after] = b, m
    payload = folder / "payload.json"
    if private is not None:
        files = read_file(private, models)
        if write:
            payload.write_text(json.dumps(files, indent=2) + "\n")
        ev.check(ev.read(payload) == files, "Changed private file")
    verify_file(ev.read(payload), models)
    names = model.MEASURED + (after,)
    layouts = {n: qc.layout(n, models[n], stats[n]) for n in names}
    rows = model.table(models, stats, raw, baseline, layouts, names)
    contrasts = {}
    for name in (before, *model.PEERS):
        contrast = qc.compare(models[name], b, outputs[name], answers["answers"])
        ev.check(contrast["same_widths_control"] == (name == before), "Unmatched plan")
        contrasts[name] = contrast
    detail = {
        "errors": check_refit(b, a),
        "layouts": layouts,
        "controls": contrasts,
        "resampling": {"repeats": qc.REPEATS, "window": qc.WINDOW, "seed": qc.SEED},
    }
    return model.save(folder, rows, detail, write)


def answers450(
    folder, records, previous, old, *, git, write=False, regrade=None, w3=False
):
    if w3:
        import w3_refit_check as module

        before, after = module.BEFORE, module.AFTER
    else:
        before, after = BEFORE, AFTER
    pairs = tuple((k, after) for k in (before, *held.OTHERS)) if w3 else PAIRS
    base = ev.read(old / "reference.json")
    panel = {}
    elapsed = {}
    for name in (*held.OTHERS, before, after):
        new = name in (before, after)
        here = folder if name == after else previous
        d = ev.read((here / "answers450" if new else old) / (name + ".json"))
        control = ev.read((here if new else records) / (name + ".json"))
        ev.check(
            d["profile"] == name and d["protocol"] == base["protocol"],
            "Changed evaluation",
        )
        final_summary.audit(d, base, control, git)
        if new:
            ev.check(
                d["engine"] == "classic"
                and d["cache"] is True
                and d["build"] == control["build"],
                "Unmatched full-model build or engine",
            )
            if regrade is not None:
                final_summary.regrade(*regrade, d)
        panel[name], elapsed[name] = d["results"], d["seconds"]
    rows, detail = held.summary(panel, elapsed, pairs=pairs)
    return held.save(folder, rows, detail, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=None)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--previous", type=Path, default=model.OUT)
    p.add_argument("--holdout", type=Path, default=final_summary.DEST)
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--answers450", action="store_true")
    p.add_argument("--regrade", type=Path, nargs=2, metavar=("ROOT", "PRIVATE"))
    p.add_argument("--w3", action="store_true", help="Compare ring-mid and refit-w3")
    a = p.parse_args()
    if a.folder is None:
        a.folder = ev.OUT.parent / "w3-refit" if a.w3 else OUT
    if a.regrade is not None and not a.answers450:
        p.error("Use --answers450 for regrading")
    if a.answers450:
        print(
            answers450(
                a.folder,
                a.records,
                a.previous,
                a.holdout,
                git=a.git,
                w3=a.w3,
                write=a.write,
                regrade=a.regrade,
            ),
            end="",
        )
    else:
        print(
            experiment(
                a.folder,
                a.records,
                a.previous,
                git=a.git,
                w3=a.w3,
                write=a.write,
                private=a.private,
            ),
            end="",
        )
