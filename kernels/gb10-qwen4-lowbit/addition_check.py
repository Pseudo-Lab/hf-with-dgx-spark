"""Audit all Korean addition responses under the predeclared carry split."""

import argparse
import json
from pathlib import Path

import addition as task
import evidence as ev
import queue_arithmetic_check as prior
import retrieval_check
import search_check

OUT = prior.OUT.parent / "addition"
PLAN = "a9afaa138b30bf739892a28ff9f95fb3850e826cc3bbd32790d49733fbce095d"
REVISION = "89e896045da648a0d3182dbbf2f15464c05db78a"
SOURCES = prior.SOURCES | {"addition.py", "addition_run.py", "addition_check.py"}
N = 256
OPTIONS = prior.code.queue.args
ANCHOR = [
    248045,
    8678,
    198,
    24342,
    286,
    4879,
    369,
    716,
    310,
    974,
    13,
    248046,
    198,
    248045,
    846,
    198,
    19,
    18,
    150933,
    64184,
    220,
    16,
    24,
    19779,
    90441,
    46795,
    48650,
    199602,
    206112,
    179747,
    70091,
    160589,
    32762,
    189291,
    13,
    248046,
    198,
    248045,
    74455,
    198,
    248068,
    248069,
]
TRIALS = ("wide", "vectors")


def questions():
    return task.questions()


def prompt(values):
    return task.prompt(*values)


def expected(values):
    return sum(values)


def validate_inputs(pairs, prompts):
    ev.check(len(pairs) == N and ev.fingerprint(pairs) == PLAN, "Changed panel")
    ev.check(
        prompts == [task.ids(ANCHOR, a, b) for a, b in pairs],
        "Wrong prompt, order or template",
    )


def config(name):
    ev.check(name in TRIALS, "Unknown queue")
    return {
        "panels": "both",
        "state": "p8w16",
        "rust_vocab32": True,
        "vector_tiles": name == "vectors",
        "vector_state": name == "vectors",
    }


def queue(key, d, serial, *, mixed=False):
    tag = key.split("-")[0]
    rows = serial[::-1] if key.endswith("-reverse") else serial
    c = d["capture"]
    vector = tag == "vectors"
    kind = "w3_vector" if vector else "w3_planar"
    route = "gather_tile_vectors_live"
    ev.check(
        d["schedule"] == prior.schedule(rows)
        and d["results"] == rows
        and d["variant"] == (config(tag) | ({"mixed_panel": True} if mixed else {})),
        "Scores, cache or release changed",
    )
    ev.check(
        c["vocab"] == 1
        and c["calls"] == [kind + "_tiles_up", kind + "_tiles_down"] * 40
        and c["route"] == 40 * int(vector)
        and c["state"] == {("batch_delta16_v8" if vector else "batch_delta16_l8"): 120}
        and c["name"] == route
        and c["released"] is True,
        "Wrong queue implementation",
    )


def score(a, b, item, *, length=prior.LENGTH):
    expected = a + b
    strict = prior.check_sum(expected, item, length=length)
    if strict:
        ev.check(
            item["text"] == str(expected), "Answer text disagrees with exact digits"
        )
    value = task.number(a, b, item["text"], item["proof"]["eos"])
    return {
        "strict": strict,
        "numeric": value == expected,
        "wrong": value is not None and value != expected,
        "unparsed": value is None,
    }


def tally(outcomes):
    return {
        k: sum(int(item[k]) for item in outcomes)
        for k in ("strict", "numeric", "wrong", "unparsed")
    }


def protocol(d, name, refs, git, *, plan, revision, sources, document):
    retrieval_check.provenance(d, refs[0], sources, git, builds=search_check.BUILDS)
    native = name == prior.REF
    ev.check(
        d["profile"] == name
        and d["panel"] == plan
        and d["preregistered"] == revision
        and d["settings"] == prior.code.settings(name)
        and d["checkpoint"] == (None if native else refs[3])
        and d["control"] == ev.fingerprint(refs[0 if native else 1]["traces"])
        and d["limit"] == prior.example.LIMIT
        and 0 < d["peak"] < 100 * (1 << 30)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed model, layout or preregistration",
    )
    if git:
        import subprocess

        # The sources are built in a separate worktree. Check the committed
        # plan itself; the public PR gives independent chronology.
        contents = subprocess.check_output(
            ["git", "show", revision + ":reports/qwen4-gb10/" + document],
            cwd=ev.ROOT,
        )
        ev.check(plan.encode() in contents, "Missing panel digest")


def audit_one(d, name, refs, git):
    protocol(
        d,
        name,
        refs,
        git,
        plan=PLAN,
        revision=REVISION,
        sources=SOURCES,
        document="addition-plan.md",
    )
    pairs = task.questions()
    validate_inputs(pairs, d["inputs"])
    outcomes = [
        score(a, b, item) for (a, b), item in zip(pairs, d["serial"], strict=True)
    ]
    expected = (
        {k + s for k in TRIALS for s in ("", "-reverse")} if name == prior.W3 else set()
    )
    ev.check(set(d["queue"]) == expected, "Missing queue")
    if expected:
        gold = [z["proof"] for z in d["serial"]]
        for k, v in d["queue"].items():
            queue(k, v, gold)
    total = sum(z["proof"]["tokens"] for z in d["serial"])
    return (
        {
            "all": tally(outcomes),
            "strata": [tally(outcomes[i::4]) for i in range(4)],
            "tokens": total,
            "logits": total * ev.V,
            "strict_errors": [j for j, v in enumerate(outcomes) if not v["strict"]],
            "wrong": [j for j, v in enumerate(outcomes) if v["wrong"]],
        },
        outcomes,
    )


def audit(a):
    result = {}
    builds = set()
    for name in prior.PROFILES:
        d = ev.read(a.folder / (name + ".json"))
        ref = prior.code.fidelity.reference(a, name)
        record, outcomes = audit_one(d, name, ref, a.git)
        builds.add(ev.fingerprint(d["build"]))
        if name == prior.REF:
            gold = d["serial"]
            truth = outcomes
        if name == prior.EXACT:
            ev.check(gold == d["serial"], "Changed exact reference")
        for score_key in ("strict", "numeric"):
            record[score_key] = task.paired(
                [z[score_key] for z in truth], [z[score_key] for z in outcomes]
            )
        pairs = list(zip(gold, d["serial"], strict=True))
        record.update(
            first_changed=sum(x["ids"][0] != y["ids"][0] for x, y in pairs),
            changed=sum(x["ids"] != y["ids"] for x, y in pairs),
            same_logits=sum(
                x["proof"]["logits"] == y["proof"]["logits"] for x, y in pairs
            ),
            same_cache=sum(
                x["proof"]["cache"] == y["proof"]["cache"] for x, y in pairs
            ),
        )
        result[name] = record
    ev.check(len(builds) == 1, "Mixed builds")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    OPTIONS(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(a)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Changed panel scores")
    print(result)


if __name__ == "__main__":
    main()
