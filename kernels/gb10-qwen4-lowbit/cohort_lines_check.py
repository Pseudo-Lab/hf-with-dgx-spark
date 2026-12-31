"""Check independent public generations and repeated JSONL CLI responses offline."""

import argparse
import json
from pathlib import Path

import dgpp_http_check as http
import evidence as ev
import ragged_cohort_check as ragged
import retrieval_check
import search_check

OUT = ev.OUT.parent / "cohort-lines"
check = ev.check
DENSE = http.slots.DENSE
EXTRA = {
    "short": "2+3=?",
    "mixed": "한 문장으로 답해 주세요. 열차가 한 시간에 60킬로미터를 일정하게 달린다면 30분 동안 몇 킬로미터를 이동하나요?",
}
INPUTS = http.slots.REQUESTS | {
    "short": (27, "df9394e4510db309c93ddcab06634fea9d9e479fd242054721a1a69fda9dbd76"),
    "mixed": (61, "1f91fc97c5ec5aace5dc1828668e70a7ae68578c46635baf9caa7d5b01fc88da"),
}
SOURCE = http.SOURCE | {
    "generate_cohort.py",
    "cohort_lines_check.py",
    "cohort_lines_run.py",
    "generate.py",
    "gb10_memory.py",
}
PLAN = ((None, 0), ("short", 1), ("mixed", 0), ("short", 0), ("mixed", 1), (None, 1))


KOREAN = {"ko" + k[-1]: v for k, v in ragged.EXTRA.items()}
MIXED = {k: v[1:] for k, v in KOREAN.items()}
PACKED_SOURCE = SOURCE | ragged.SOURCE


def controls(root, profile, git):
    """Compare the original CLI on both stopping cases plus isolated Korean outputs."""
    old = ragged.reference(root, profile, git)
    data = ev.read(root / "ragged-cohort" / (profile + ".json"))
    check(
        ragged.audit(data, old, git)
        == ev.read(root / "ragged-cohort" / "summary.json")[profile],
        "Different mixed prompt parent",
    )
    serial = {"ko" + k[-1]: data["serial"][k] for k in ragged.EXTRA}
    check(all(not x["eos"] for x in serial.values()), "Need complete Korean references")
    previous = ev.read(root / "cohort-lines" / (profile + ".json"))
    check(
        audit(previous, old, git)
        == ev.read(root / "cohort-lines" / "summary.json")[profile],
        "Changed CLI reference",
    )
    by_key = {
        k: t
        for b in previous["batches"]
        for k, t in zip(b["keys"], b["answers"], strict=True)
    }
    return old, serial, by_key, [data["verified"], previous["verified"]]


def keys(i, packed=0):
    test, reverse = PLAN[i]
    group = http.keys(0)
    if packed and test != "mixed":
        group = ["ko" + k[-1] if k in ragged.EXTRA else k for k in group]
    if test:
        group[0] = test
    return group[::-1] if reverse else group


def options(profile, packed=0):
    check(type(packed) is int and packed in (0, 4, 8), "Invalid group width")
    check(profile in http.PROFILES, "Invalid profile")
    return [
        "--jsonl",
        "--join-prefill",
        str(packed or 8),
        *(["--pack-chunks"] if packed else []),
        "--projections",
        "routes",
        "--include-ids",
        "--max-new-tokens",
        str(http.N),
    ] + (["--bf16-tiles"] if profile == DENSE else ["--w3-cache"])


def timing(i, r, profile, total, packed=0):
    s = r["summary"]
    dt = s["generation_seconds"]
    wall = r["wall_ns"]
    check(
        type(wall) is int
        and 0 < wall < 1200 * 10**9
        and ev.finite(dt)
        and 0 < dt < wall / 1e9
        and type(s["verifications"]) is int
        and 0 < s["verifications"] <= http.N
        and s["aggregate_tps"] == total / dt
        and type(s["batch"]) is int
        and s["batch"] == i
        and s["requests"] == 8
        and s["depth"] == 3
        and s["projections"] == "routes"
        and type(s["join_prefill"]) is int
        and s["join_prefill"] == (packed or 8)
        and s.get("pack_chunks", False) is bool(packed)
        and s["join_eligible"] is (PLAN[i][0] != "short")
        and s["target"] == ("bf16" if profile == DENSE else "w3")
        and s["fixed"] is False
        and s["window_limit"] == 0
        and s["staged_prefill"] is False
        and s["output_tokens"] == total,
        "Invalid CLI timing or mode",
    )
    if i == 0:
        setup = s["setup_seconds"]
        check(
            ev.finite(setup) and 0 < setup and setup + dt < wall / 1e9,
            "Invalid first setup",
        )
    else:
        check("setup_seconds" not in s, "Rebuilt worker")
    return dt, wall


def response(t, key, serial):
    n = t["tokens"]
    check(
        type(n) is int
        and 1 <= n <= http.N
        and (n == http.N or t["finish"] == "stop")
        and t["finish"] in ("length", "stop")
        and (t["prompt_tokens"], t["input"])
        == tuple((MIXED if key in MIXED else INPUTS)[key]),
        "Invalid response",
    )
    for k in ("output", "printed", "text"):
        ev.sha(t[k])
    if key in serial:
        ref = serial[key]
        check(
            n == http.N
            and t["finish"] == "length"
            and t["output"] == ref["output"]
            and t["text"] == ref["text"],
            "CLI output differs from independent decoding",
        )


def audit(d, old, git, *, packed=0, extra=None):
    sources = PACKED_SOURCE if packed else SOURCE
    retrieval_check.provenance(d, old, sources, git, builds=search_check.BUILDS)
    profile = d["profile"]
    check(
        profile == old["profile"]
        and d["parent"] == old["verified"]
        and all(d["sources"][k] == v for k, v in old["sources"].items())
        and d["weights"] == old["weights"]
        and d["options"] == options(profile, packed)
        and len({m["kernel"]["commit"] for m in d["build"].values()}) == 1
        and all(
            m["kernel-builder"] == old["build"][k]["kernel-builder"]
            for k, m in d["build"].items()
        ),
        "Invalid CLI parent or kernel",
    )
    serial = old["serial"]
    previous = {}
    if packed:
        new, previous, parents = extra
        check(
            d["mixed_parents"] == parents
            and new.keys() == KOREAN.keys()
            and previous.keys() == INPUTS.keys(),
            "Wrong controls",
        )
        serial = serial | new
    seen = {}
    durations = []
    lengths = []
    checked = 0
    walls = 0
    check(len(d["batches"]) == len(PLAN), "Incomplete stream")
    for i, b in enumerate(d["batches"]):
        check(
            b["keys"] == keys(i, packed) and len(b["answers"]) == 8, "Wrong slot order"
        )
        n = 0
        for item, key in zip(b["answers"], keys(i, packed), strict=True):
            response(item, key, serial)
            check(seen.setdefault(key, item) == item, "Different output on re-entry")
            if key in previous:
                check(item == previous[key], "Mismatch with the original CLI")
            if key in serial:
                checked += item["tokens"]
            n += item["tokens"]
        lengths.append(n)
        dt, wall = timing(i, b, profile, n, packed)
        durations.append(dt)
        walls += wall
    check(
        set(seen) == set(INPUTS) | (set(KOREAN) if packed else set())
        and checked == 44 * http.N,
        "Incomplete output checks",
    )
    check(
        type(d["process_ns"]) is int and walls < d["process_ns"] < 1200 * 10**9,
        "Invalid process time",
    )
    return {
        "requests": len(PLAN) * 8,
        "independent_tokens": checked,
        "extra_tokens": {k: seen[k]["tokens"] for k in EXTRA},
        "total": sum(lengths),
        "setup": d["batches"][0]["summary"]["setup_seconds"],
        "first_s": d["batches"][0]["wall_ns"] / 1e9,
        "later_s": [b["wall_ns"] / 1e9 for b in d["batches"][1:]],
        "process_s": d["process_ns"] / 1e9,
        "generation_s": sum(durations),
        "generation_tps": sum(lengths) / sum(durations),
        "process_tps": sum(lengths) * 1e9 / d["process_ns"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--packed", action="store_true")
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    folder = a.folder or (OUT.with_name("packed-lines") if a.packed else OUT)
    result = {}
    for k in http.PROFILES:
        if a.packed:
            old, *extra = controls(a.inputs, k, a.git)
            for w in (4, 8):
                key = k + "-" + str(w)
                result[key] = audit(
                    ev.read(folder / (key + ".json")), old, a.git, packed=w, extra=extra
                )
        else:
            result[k] = audit(
                ev.read(folder / (k + ".json")),
                http.reference(a.inputs, k, a.git),
                a.git,
            )
    f = folder / "summary.json"
    if a.write:
        with f.open("x") as w:
            json.dump(result, w, allow_nan=False, indent=2)
            w.write("\n")
    check(result == ev.read(f), "Invalid stream summary")
    print(result)
