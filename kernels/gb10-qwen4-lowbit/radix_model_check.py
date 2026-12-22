"""Reconstruct and audit all 84-symbol expert models and the matched PLE controls."""

import argparse
import json
from pathlib import Path

import budgets
import evidence as ev
import mix23_model_check as mix
import pair_model_check as base
import radix_score_check as score
import retrieval_check
import search_check

OUT = ev.OUT.parent / "radix-model"
SOURCES = (
    mix.SOURCES
    | set(score.SOURCES)
    | {
        "radix_model_run.py",
        "radix_model_check.py",
        "src/sign_words.rs",
        "src/rows.rs",
        "torch-ext/gb10_qwen4_lowbit/nested.py",
        "torch-ext/gb10_qwen4_lowbit/front.py",
        "src/microscale.rs",
        "torch-ext/gb10_qwen4_lowbit/lane_tables.py",
    }
)
ARMS = ("packet2", "packet3")
# Wide and packet run all 450 answers. The seven-bit tag control
# tests the same canonical assignment on both fixed timing inputs.
TAGS = ("wide2", "packet2", "packed2")
ORDER = (*TAGS, *reversed(TAGS))


def schedule(plan, arm):
    ev.check(
        arm in ARMS and plan["modes"]["84"]["layers"] == [84] * 80, "Unknown layout"
    )
    return ["84"] * 40


def payload(m, k, tag):
    ev.check(tag in TAGS and (m, k) in ((1024, 2048), (2048, 512)), "Bad panel")
    p = 256 * m * k // 32
    if tag == "wide2":
        return 16 * p
    return 8 * p + (16 * ((p + 4) // 5) if tag == "packet2" else p * 7 // 2)


def storage(plan, arm, tag):
    schedule(plan, arm)
    bits = int(arm[-1])
    ref = mix.fit.storage(0, bits)
    total = sum(40 * payload(m, k, tag) for _, m, k in mix.fit.GEOMETRY)
    n = total + ref["fixed"] + ref["tables"] + ref["ple"]
    if tag == "packet2":
        ev.check(
            n == score.fit.payload([84] * 40, bits)["bytes"], "Different packet storage"
        )
    return {"codes": total, "bytes": n, "bpw": 8 * n / budgets.PARAMETERS}


def calls(plan, arm, tag, *, grouped):
    schedule(plan, arm)
    ev.check(tag in TAGS, "Unknown dispatch")
    if tag != "packet2":
        route = "single" if tag == "packed2" and not grouped else "canonical"
        return base.calls(tag, grouped=grouped, scheme="cross128", route=route)
    if grouped:
        return ["lane_jobs", "radix84_batch_up", "radix84_batch_down"] * 40
    return ["radix84_token_up", "radix84_token_down"] * 40


def references(inputs, git):
    refs, controls, _, _, _, grams, anchors = mix.references(inputs, git)
    data, books, plan = score.verify(inputs, git)
    return refs, controls, data, books, plan, grams, anchors


def identities(inputs, arm):
    return mix.identity_record(inputs, arm, schedule(inputs[4], arm))


def conversion(d, inputs, arm):
    _, _, data, _, plan, grams, _ = inputs
    check = base.lane.base.prefix.positive
    encode = 0
    ns = dict.fromkeys(TAGS, 0)
    sizes = dict.fromkeys(TAGS, 0)
    hashes = set()
    for j, (z, row) in enumerate(zip(d["matrices"], data["rows"], strict=True)):
        side, m, k = mix.fit.GEOMETRY[j % 2]
        ev.check(
            all(z[a] == row[a] for a in ("layer", "side", "input"))
            and side == z["side"]
            and z["canonical"] == row["candidates"]["84"]["words"]
            and check(z["encode_ns"])
            and z["stores"].keys() == set(TAGS),
            "Changed input or code relative to CPU",
        )
        encode += z["encode_ns"]
        for tag, store in z["stores"].items():
            ev.check(
                check(store["ns"])
                and store["bytes"] == payload(m, k, tag)
                and store["values"] == 256 * m * k,
                "Changed number of values or bytes",
            )
            ev.sha(store["sha256"])
            hashes.add(store["sha256"])
            sizes[tag] += store["bytes"]
            ns[tag] += store["ns"]
    ev.check(
        len(hashes) == 80 * len(TAGS)
        and all(sizes[t] == storage(plan, arm, t)["codes"] for t in TAGS)
        and check(d["prepare_ns"])
        and encode + sum(ns.values()) < d["prepare_ns"],
        "Unexpected conversion totals",
    )
    return {
        "encode_s": encode / 1e9,
        "pack_s": {k: v / 1e9 for k, v in ns.items()},
        "expert_s": d["prepare_ns"] / 1e9,
        "checked_values": budgets.EXPERTS,
        "ple_s": mix.embedding(d, grams, int(arm[-1])),
    }


def audit(d, inputs, arm, git, *, extra_sources=frozenset()):
    refs, controls, _, _, plan, _, _ = inputs
    ev.check(arm in ARMS, "Unexpected model")
    retrieval_check.provenance(
        d, refs[0], SOURCES | extra_sources, git, builds=search_check.BUILDS
    )
    sizes = {tag: storage(plan, arm, tag) for tag in TAGS}

    def spec(tag):
        return (
            sizes[tag]["bytes"],
            calls(plan, arm, tag, grouped=False),
            calls(plan, arm, tag, grouped=True),
        )

    result = mix.paired_report(
        d,
        refs,
        controls,
        arm,
        identities(inputs, arm),
        conversion(d, inputs, arm),
        sizes,
        spec,
        ORDER,
        TAGS[:2],
    )
    result["tag_cost"] = base.prompt.summary(
        d, stream=True, arms_order=("packed2", "packet2")
    )
    return result


def matched(cells):
    names = {
        "scalar25": "mix2",
        "scalar35": "mix3",
        "pair25": "packet2",
        "pair35": "packet3",
    }
    effects = {
        "scalar_width": "ple_mix",
        "pair_width": "ple_packet",
        "pair_at_25": "experts_w2",
        "pair_at_35": "experts_w3",
        "interaction": "interaction",
    }
    return mix.effects_of(cells, names, effects)


def study(folder, inputs, git):
    refs = references(inputs, git)
    prior = inputs / "mix23-model"
    anchors = ev.read(prior / "summary.json")
    ev.check(mix.study(prior, inputs, git) == anchors, "Changed allocation control")
    models = {}
    old = {}
    studies = {}
    cells = {}
    for arm in ARMS:
        d = models[arm] = ev.read(folder / (arm + ".json"))
        studies[arm] = audit(d, refs, arm, git)
        name = "mix" + arm[-1]
        c = old[name] = ev.read(prior / (name + ".json"))
        ev.check(
            c["verified"] == anchors["runs"][name]
            and all(
                d[k] == c[k]
                for k in (
                    "controls",
                    "anchors",
                    "fit",
                    "revision",
                    "source",
                    "inputs",
                    "panel",
                    "capacity",
                    "ple_fit",
                )
            )
            and [(x["source"], x["packed"]) for x in d["shards"]]
            == [(x["source"], x["packed"]) for x in c["shards"]],
            "Expected identical embeddings and benchmark inputs",
        )
        for key, model in ((name, c), (arm, d)):
            cells[key] = [x["result"] for x in model["passes"][0]["answers"]]
    a, b = models.values()
    ev.check(
        all(a[k] == b[k] for k in ("build", "sources", "assignment", "fit_all")),
        "Different packets",
    )
    for x, y in zip(a["matrices"], b["matrices"], strict=True):
        ev.check(
            x["canonical"] == y["canonical"]
            and all(x["stores"][k]["sha256"] == y["stores"][k]["sha256"] for k in TAGS),
            "Changed expert bytes across embedding controls",
        )
    return {
        "runs": {k: v["verified"] for k, v in (old | models).items()},
        "models": studies,
        "comparison": matched(cells),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = study(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    s = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        path.write_text(s)
    ev.check(path.read_text() == s, "Stale packet summary")
    print(result["comparison"]["scores"], result["models"]["packet2"]["storage"])
