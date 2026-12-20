"""Independent checks for the three-bit Qwen4 budget and its two controls."""

import argparse
import json
from pathlib import Path

import budgets
import evidence as ev
import holdout
import mix23_check as fit
import pair_model_check as base
import ple_fit_check as ple
import retrieval_check
import search_check
import table_contrasts

OUT = ev.OUT.parent / "mix23-model"
SOURCES = (
    base.SOURCES
    | base.extra("cross128")
    | set(fit.SOURCES)
    | {
        "mix23_model_run.py",
        "mix23_model_check.py",
        "ple_fit_check.py",
        "ple_fit_run.py",
        "accuracy.py",
        "table_contrasts.py",
    }
)
ARMS = ("mix2", "mix3", "cross2")
CONTROL = "cross3"
TAGS = base.lane.modes(2)
ORDER = base.lane.order(2)


def schedule(plan, arm):
    ev.check(arm in (*ARMS, CONTROL), "Unknown assignment")
    return plan["schedule"] if arm.startswith("mix") else ["cross128"] * 40


def storage(plan, arm, tag):
    ev.check(tag in TAGS, "Bad layout")
    small = sum(k != "cross128" for k in schedule(plan, arm))
    return fit.storage(small, int(arm[-1]), padded=tag == "wide2")


def calls(plan, arm, tag, *, grouped):
    result = []
    for k in schedule(plan, arm):
        route = (
            "single"
            if k == "cross128" and not grouped and tag == "packed2"
            else "canonical"
        )
        result += base.calls(tag, grouped=grouped, scheme=k, route=route)[
            : 3 if grouped else 2
        ]
    return result


def packed(grams, i, bits):
    shard = grams["full"][i]
    ev.check(shard["shard"] == i, "Bad PLE order")
    (record,) = (t for t in shard["records"] if t["config"] == ple.config(bits, True))
    return {"shard": i, "source": shard["source"], "packed": record["packed"]}


def references(inputs, git):
    refs, controls = base.references(inputs, git, 2, scheme="cross128")
    data, books, plan = fit.verify(inputs, git=git)
    grams = ev.read(inputs / "ple-fit/result.json")
    ple.audit(grams, inputs, git)
    anchors = {}
    for name in fit.SCHEMES:
        d = ev.read(inputs / (name + "-model") / "model2.json")
        sources = base.SOURCES | base.extra(name)
        # Guard the pinned artifacts against changing only the model's label
        # or an individual packed matrix. Their full reports have separate audits.
        ev.check(
            d["scheme"] == name and d["bits"] == 2 and d["source"] == refs[3],
            "Different control",
        )
        ev.check(
            d["verified"]
            == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
            "Altered control",
        )
        ev.check(
            len(d["matrices"]) == 80 and set(d["sources"]) == sources,
            "Missing matrix or source",
        )
        for j, matrix in enumerate(d["matrices"]):
            cpu = data["rows"][j]
            ev.check(
                matrix["input"] == cpu["input"] == refs[-1][j]["input"]
                and matrix["canonical"] == cpu["candidates"][name]["words"],
                "All codewords must match Rust on CPU",
            )
        anchors[name] = d
    return refs, controls, data, books, plan, grams, anchors


def identities(refs, arm):
    return identity_record(refs, arm, schedule(refs[4], arm))


def identity_record(refs, arm, assignment):
    _, controls, data, _, _, grams, anchors = refs
    return {
        "arm": arm,
        "assignment": assignment,
        "fit_all": data["verified"],
        "controls": {k: v["verified"] for k, v in controls.items()},
        "anchors": {k: v["verified"] for k, v in anchors.items()},
        "ple_fit": grams["verified"],
    }


def conversion(d, inputs, arm):
    _, _, _, _, plan, grams, anchors = inputs
    check = base.lane.base.prefix.positive
    target = schedule(plan, arm)
    ev.check(len(d["matrices"]) == 80, "Missing matrix")
    encode = 0
    ns = dict.fromkeys(TAGS, 0)
    sizes = dict.fromkeys(TAGS, 0)
    for j, z in enumerate(d["matrices"]):
        row = anchors[target[j // 2]]["matrices"][j]
        ev.check(
            all(z[k] == row[k] for k in ("layer", "side", "input", "canonical"))
            and check(z["encode_ns"])
            and z["stores"].keys() == set(TAGS),
            "Changed expert or assignment",
        )
        encode += z["encode_ns"]
        for k, v in z["stores"].items():
            ev.check(
                check(v["ns"])
                and all(
                    v[u] == row["stores"][k][u] for u in ("bytes", "values", "sha256")
                ),
                "Different payload",
            )
            sizes[k] += v["bytes"]
            ns[k] += v["ns"]
    ev.check(
        all(sizes[t] == storage(plan, arm, t)["codes"] for t in TAGS)
        and check(d["prepare_ns"])
        and encode + sum(ns.values()) < d["prepare_ns"],
        "Wrong conversion",
    )
    return {
        "encode_s": encode / 1e9,
        "pack_s": {k: v / 1e9 for k, v in ns.items()},
        "expert_s": d["prepare_ns"] / 1e9,
        "checked_values": budgets.EXPERTS,
        "ple_s": embedding(d, grams, int(arm[-1])),
    }


def embedding(d, grams, bits):
    rows = d["shards"]
    check = base.lane.base.prefix.positive
    ev.check(len(rows) == 128 and check(d["ple_ns"]), "Incomplete embedding")
    measured = 0
    for i, r in enumerate(rows):
        expected = packed(grams, i, bits)
        ev.check(all(r[k] == v for k, v in expected.items()), "Changed PLE shard")
        if bits == 2:
            ev.check(
                check(r["ns"])
                and r["calls"] == ple.calls(ple.tables.BLOCK, 2, True, "D"),
                "Different fitter",
            )
            measured += r["ns"]
        else:
            ev.check(r == expected, "Unexpected PLE conversion")
    ev.check(d["ple_ns"] > measured, "Impossible PLE time")
    return d["ple_ns"] / 1e9


def audit(d, inputs, arm, git):
    refs, controls, _, _, plan, _, _ = inputs
    ev.check(arm in ARMS, "Unexpected model")
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)

    def spec(tag):
        return (
            storage(plan, arm, tag)["bytes"],
            calls(plan, arm, tag, grouped=False),
            calls(plan, arm, tag, grouped=True),
        )

    return paired_report(
        d,
        refs,
        controls,
        arm,
        identities(inputs, arm),
        conversion(d, inputs, arm),
        {tag: storage(plan, arm, tag) for tag in TAGS},
        spec,
        ORDER,
        TAGS,
    )


def paired_report(
    d, refs, controls, arm, metadata, convert, sizes, spec, order, comparison
):
    """Use the same input, byte, trace and grading checks for both grids."""
    ev.check(
        all(d[k] == v for k, v in metadata.items())
        and d["bits"] == 2
        and d["source"] == refs[3]
        and d["fit"] == refs[4]["verified"]
        and d["panel"] == refs[1]["verified"]
        and d["inputs"] == holdout.INPUT_SHA
        and d["capacity"] == 2048
        and type(d["peak"]) is int
        and d["peak"] >= max(v["bytes"] for v in sizes.values()),
        "Changed inputs or peak",
    )

    first = base.paired_passes(d, 2, spec, order=order)
    quality = base.lane.base.quality(first, base.panel.INDICES, *refs[1:3])
    results = [x["result"] for x in first]
    grades = holdout.validate(
        {
            "results": results,
            "profile": arm,
            "revision": d["revision"],
            "protocol": refs[1]["protocol"],
        },
        refs[1],
    )
    return {
        "arm": arm,
        "conversion": convert,
        "peak": d["peak"],
        "quality": quality,
        "panel": grades,
        "tokens": quality["tokens"],
        "fp32_logits": ev.V * quality["tokens"],
        "cache_values": sum(
            ev.cache_size(x["cache"], x["prompt"] + x["result"]["length"] - 1)
            for x in first
        ),
        "proof": ev.fingerprint(first),
        "contrasts": base.panel.contrasts(
            controls, results, controls=("reference", "scalar")
        ),
        "storage": sizes,
        **base.prompt.summary(d, stream=True, arms_order=comparison),
    }


def factorial(cells):
    # Positive differences mean an improvement from spending *more* bits.
    names = {
        "scalar25": "mix2",
        "scalar35": "mix3",
        "pair25": "cross2",
        "pair35": "cross3",
    }
    effects = {
        "scalar_width": "ple_mix",
        "pair_width": "ple_cross",
        "pair_at_25": "experts_w2",
        "pair_at_35": "experts_w3",
        "interaction": "interaction",
    }
    return effects_of(cells, names, effects)


def effects_of(cells, names, effects):
    ev.check(cells.keys() == set(names.values()), "Missing condition")
    raw = table_contrasts.audit({k: cells[v] for k, v in names.items()})
    for key in ("scores", "digests"):
        raw[key] = {names[k]: v for k, v in raw[key].items()}
    raw["effects"] = {effects[k]: v for k, v in raw["effects"].items()}
    return raw


def study(folder, inputs, git):
    refs = references(inputs, git)
    baseline = refs[-1]["cross128"]
    old = inputs / "cross128-model" / "summary2.json"
    ev.check(
        base.audit(baseline, refs[:2], git, 2, scheme="cross128") == ev.read(old),
        "Stale cross128 control",
    )
    records = {CONTROL: baseline}
    summaries = {}
    for arm in ARMS:
        d = records[arm] = ev.read(folder / (arm + ".json"))
        summaries[arm] = audit(d, refs, arm, git)
        ev.check(
            all(
                d[k] == baseline[k]
                for k in (
                    "controls",
                    "fit",
                    "revision",
                    "panel",
                    "inputs",
                    "source",
                    "capacity",
                )
            ),
            "Original experiment changed",
        )
        ev.check(
            all(d[k] == records[ARMS[0]][k] for k in ("build", "sources")),
            "Changed build",
        )
    cells = {
        k: [x["result"] for x in v["passes"][0]["answers"]] for k, v in records.items()
    }
    for rows in zip(*cells.values(), strict=True):
        for a in rows:
            for b in rows:
                ev.check(
                    a["ids_sha256"] == b["ids_sha256"]
                    and (
                        a["output_sha256"] != b["output_sha256"]
                        or a["correct"] == b["correct"]
                    )
                    and (a["logits_sha256"] != b["logits_sha256"] or a == b),
                    "Inconsistent matched answers",
                )
    return {
        "runs": {k: d["verified"] for k, d in records.items()},
        "models": summaries,
        "comparison": factorial(cells),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = study(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale three-bit report")
    print(
        result["comparison"]["scores"], result["models"]["mix2"]["storage"]["packed2"]
    )


if __name__ == "__main__":
    main()
