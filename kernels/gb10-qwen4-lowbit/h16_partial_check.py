"""Audit the 3.75 bpw paired H16 plans against their exact parent checkpoint."""

import argparse
import json
from pathlib import Path

import budgets
import evidence as ev
import h16_allocation_check as choice
import h16_effects
import parity_inventory as inv
import parity_model_check as model
import plans
import quant_compare as qc
import summarize

OUT = ev.OUT.parent / "h16-partial"
PRIMARY = "joint-h16"
CONTROLS = ("even-h16", "matched-h16")
NAMES = (PRIMARY, *CONTROLS)


def selected(extras, mask):
    result = {}
    ev.check(
        len(mask) == 40 and all(type(m) is int and 0 <= m < 4 for m in mask),
        "Invalid projection mask",
    )
    for i, entry in enumerate(mask):
        for part, flag in (("up", 2), ("down", 1)):
            if entry & flag:
                name = f"{inv.ROOT}{i}.mlp.experts.{part}.code"
                result[name] = extras[name]
    return result


def scan(private, runs):
    # Publish only metadata and digests. Read every portable tensor, including
    # the originals, so the public manifest can reselect *specific* residuals.
    result = {}
    for name in (inv.CODED, *NAMES):
        spec = runs[name]
        mask = spec["options"].get("h16_mask")
        meta, tensors, digest, n = inv.inspect_file(private / (name + ".safetensors"))
        fmt = "parity" if mask is None else "partial"
        expected = {
            "plan": [[3, 3]] * 40,
            "group": 128,
            "compact": True,
            "dense": "hybrid",
            "ple_bits": 3,
            "sign_code": "h16",
        }
        if mask is not None:
            expected["h16_mask"] = mask
        layout = json.loads(meta["layout"], object_pairs_hook=inv._once)
        ev.check(
            meta["format"] == f"gb10-qwen4-lowbit-{fmt}-v1"
            and ev.fingerprint(layout) == ev.fingerprint(expected),
            "Unexpected partial H16 header",
        )
        common, extras = inv.separate(tensors, True, mask=mask)
        if mask is None:
            result["codes"] = extras
        result[name] = {
            "groups": inv.groups(common),
            "extra_sha256": ev.fingerprint(extras),
            "extra_bytes": sum(entry[2] for entry in extras.values()),
            "header": n,
            "sha256": digest,
            "bytes": n + sum(item[2] for item in tensors.values()),
        }
    result["verified"] = ev.fingerprint(result)
    return result


def validate(data, parent, runs):
    expected = parent[inv.CODED]
    ev.check(
        set(data) == {"verified", "codes", inv.CODED, *NAMES}
        and data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"})
        and len(data["codes"]) == 80
        and ev.fingerprint(data["codes"]) == expected["extra_sha256"],
        "Changed H16 inventory",
    )
    for name in (inv.CODED, *NAMES):
        run = runs[name]
        row = data[name]
        mask = run["options"].get("h16_mask", [3] * 40)
        extras = selected(data["codes"], mask)
        ev.sha(row["sha256"])
        ev.check(
            row["groups"] == expected["groups"]
            and row["extra_sha256"] == ev.fingerprint(extras)
            and row["extra_bytes"]
            == sum(v[2] for v in extras.values())
            == 12 * budgets.UNIT // 128 * sum(mask)
            and row["sha256"] == run["cache"]["sha256"]
            and row["bytes"] == run["cache"]["bytes"]
            and type(row["header"]) is int
            and 8 < row["header"] <= 4 * 2**20 + 8
            and row["bytes"] - row["header"] == run["model_bytes"],
            "Changed common bytes, residuals or cache",
        )


def validate_run(b, a, scores, plan):
    ev.check(
        ev.fingerprint([b["options"], b["storage"]]) == ev.fingerprint(plan)
        and b["weights"] == a["weights"]
        and b["interleaved"] == a["interleaved"]
        and b["selected"] == {"source": scores["cache"], "scores": scores["verified"]}
        and b["selected"]["source"] == a["cache"]["sha256"]
        and b["storage"]["resident_model_bytes"] <= choice.LIMIT
        and b["model_bytes"] + 68 * 12 * budgets.UNIT // 128 == a["model_bytes"],
        "Wrong policy, weights or storage limit",
    )


def experiment(folder, records, previous, *, git, private=None, write=False):
    runs, stats, answers, raw, baseline = model.checked_profiles(previous, records, git)
    source = ev.read(previous / "payload.json")
    inv.validate(source, runs)
    scores = plans.allocation(records)
    choice.audit(
        scores, ev.read(records.parent / "h16-shards" / "shards.json"), git=git
    )
    natural = ev.read(records / "lossless-plus-answers.json")
    for key in NAMES:
        b = ev.read(folder / (key + ".json"))
        ready = ev.read(folder / (key + "-answers.json"))
        ev.check(b["profile"] == key, "Wrong profile")
        validate_run(b, runs[inv.CODED], scores, plans.layout(key, records))
        summarize.sources(b, git)
        summarize.sources(ready, git, answers=True)
        m = ev.validate(b, raw)
        m.update(summarize.compare(m, ev.validate(raw, raw), b, raw))
        m["quality"]["leading"] = ev.continuations(ready, b, natural)
        runs[key], stats[key], answers[key] = b, m, ready["answers"]
    ev.check(
        all(
            runs[key]["build"] == runs[PRIMARY]["build"]
            and runs[key]["sources"] == runs[PRIMARY]["sources"]
            for key in CONTROLS
        ),
        "Mismatched three-way comparison",
    )
    payload = folder / "payload.json"
    if private is not None:
        files = scan(private, runs)
        validate(files, source, runs)
        if write:
            payload.write_text(json.dumps(files, indent=2) + "\n")
        ev.check(ev.read(payload) == files, "Changed private file")
    validate(ev.read(payload), source, runs)
    names = (*inv.NAMES, *NAMES)
    layouts = {n: qc.layout(n, runs[n], stats[n]) for n in names}
    rows = model.table(runs, stats, raw, baseline, layouts, names)
    contrasts = {}
    for name in (*inv.NAMES, *CONTROLS):
        a, b = runs[name], runs[PRIMARY]
        stat = qc.compare(a, b, answers[name], answers[PRIMARY])
        stat["readability"] = h16_effects.partition(answers[name], answers[PRIMARY])
        stat["changed_masks"] = sum(
            x != y
            for x, y in zip(
                a["options"].get("h16_mask", [0 if name == inv.BASE else 3] * 40),
                b["options"]["h16_mask"],
                strict=True,
            )
        )
        contrasts[name] = stat
    detail = {
        "contrasts": contrasts,
        "layouts": layouts,
        "scores": scores["verified"],
        "resampling": {"repeats": qc.REPEATS, "window": qc.WINDOW, "seed": qc.SEED},
    }
    return model.save(folder, rows, detail, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--previous", type=Path, default=model.OUT)
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    print(
        experiment(
            a.folder, a.records, a.previous, git=a.git, private=a.private, write=a.write
        ),
        end="",
    )
