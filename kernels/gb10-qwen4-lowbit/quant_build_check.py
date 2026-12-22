"""Cross-build agreement of the recorded calibration-free Qwen4 lane tables.

The six records per bit width share fitted levels. Expert payload
sizes count only the packed words. Global codebooks and other tensors are accounted for
by the model report. This checks observations, not a determinism guarantee.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import evidence as ev
import trace_check

ROOT = ev.OUT.parent
PATHS = (
    "lane-model/model{}",
    "lane-quality/panel{}",
    "lane-prompt/prompt{}",
    "basalt-quality/packed{}",
    "basalt-local/packed{}-0",
    "basalt-local/packed{}-1",
)
PINS = {
    2: "900ef6a7e6f9b5bb0bbe6ee2ee225b90918311eee671d7af53182e6c9bfba4bd",
    3: "b318abd463e733d6a0c286e7d327cd3e3e405d3e11da1d96b161c2d95d15dba1",
}
FIT = "a63e00527e1342a754e39d5a81d249f399ecb21e3f4840a37f2a91a704782a48"
ENCODER = ("lane_assign", "lane_dictionary", "lane_pack")
SYMBOLS = (*ENCODER, "lane25_up", "lane25_down", "lane35_up", "lane35_down")
REPORT = "quant-builds.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def entry(ptx, symbol):
    """Remove only the function-local block prefix, never the block number."""
    header = b".visible .entry " + symbol.encode("ascii") + b"("
    ev.check(ptx.count(header) == 1, "Missing or duplicate entry")
    start = ptx.index(header)
    stop = ptx.index(b"\n}", start) + 2
    body = ptx[start:stop]
    ids = set(re.findall(rb"\$L__BB([0-9]+)_", body))
    ev.check(
        len(ids) <= 1 and not re.search(rb"\bcall\b", body), "Unexpected PTX structure"
    )
    return digest(re.sub(rb"\$L__BB[0-9]+_", b"$L__BB_", body))


def read_ptx(rev):
    ev.check(re.fullmatch("[0-9a-f]{40}", rev), "Invalid Git revision")
    path = "kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/device.ptx"
    raw = subprocess.check_output(["git", "show", rev + ":" + path], cwd=ev.ROOT)
    return {"ptx": digest(raw), "entries": {k: entry(raw, k) for k in SYMBOLS}}


def read_data(root, path):
    data = ev.read(root / (path + ".json"))
    seal = data.pop("verified")
    ev.check(ev.fingerprint(data) == seal, "Changed measurement " + path)
    return data | {"verified": seal}


def materials(row, b):
    tag = f"packed{b}"
    ledger = []
    for i, item in enumerate(row["matrices"]):
        side, size = (("gate_up_proj", 2**29), ("down_proj", 2**28))[i % 2]
        obj = item["stores"][tag]
        ev.check(
            (item["layer"], item["side"], obj["values"], obj["bytes"])
            == (i // 2, side, size, size * (8 * b + 4) // 64),
            "Changed geometry or storage",
        )
        for value in (item["input"], item["canonical"], obj["sha256"]):
            ev.sha(value)
        ledger.append([item["input"], item["canonical"], obj["sha256"]])
    ev.check(len(ledger) == 80, "Incomplete weight ledger")
    return {
        key: ev.fingerprint([e[j] for e in ledger])
        for j, key in enumerate(("input", "canonical", "packed"))
    }


def answers(data, b):
    x = data[0]["passes"][1]
    y = data[1]["passes"][0]
    z = data[2]["passes"]
    ev.check(
        x["mode"] == y["mode"] == f"packed{b}"
        and x["traces"] == y["traces"]
        and set(x["traces"]) == ev.CASES.keys()
        and all(p["traces"] == ev.fingerprint(x["traces"]) for p in z),
        "Different fixed output, logit or state",
    )
    for key, r in x["traces"].items():
        ev.trace(r, key)
    panel = {v["index"]: v for v in y["answers"]}
    subset = x["answers"]
    ev.check(
        len(panel) == len(y["answers"]) == 450
        and len(subset) == len({s["index"] for s in subset}) == 38
        and all(panel[v["index"]] == v for v in subset)
        and [v["answers"] for v in z] == [ev.fingerprint(subset)] * 2 + [None] * 2,
        "Changed overlapping answers",
    )
    tokens = sum(v["result"]["length"] for v in subset)
    return {
        "fixed": ev.fingerprint(x["traces"]),
        "fixed_tokens": 128 * len(ev.CASES),
        "answers": ev.fingerprint(subset),
        "natural_tokens": tokens,
        "natural": len(subset),
        "natural_logits": tokens * ev.V,
    }


def teacher(a, b, c):
    first = a["scores"]
    second = b["records"] + c["records"]
    ev.check(len(first) == len(second) == 410, "Missing teacher-forced input")
    tokens = 0
    evidence = []
    for i, (x, y) in enumerate(zip(first, second, strict=True)):
        ev.check(
            x["index"] == y["index"] == i
            and x["bf16"] == y["bf16"]
            and x["lanes"] == y["lanes"],
            "Changed BF16 logits or dispatch",
        )
        ev.sha(x["bf16"])
        tokens += x["tokens"]
        evidence.append(x["bf16"])
    ev.check(tokens == 264336, "Incomplete teacher-forced logits")
    return {
        "teacher": ev.fingerprint(evidence),
        "teacher_inputs": len(evidence),
        "teacher_tokens": tokens,
        "teacher_logits": tokens * ev.V,
    }


def measure(root, b, fit):
    rows = [read_data(root, path.format(b)) for path in PATHS]
    ev.check(ev.fingerprint([r["verified"] for r in rows]) == PINS[b], "Unpaired runs")
    revisions = []
    common = materials(rows[0], b)
    for i, r in enumerate(rows):
        trace_check.environment(r, rows[0])
        build = r["build"][ev.HERE.name]["kernel"]
        ev.check(
            build["dirty"] is False
            and r["source"] == rows[0]["source"]
            and r["sample"] == fit["words"][str(b)]
            and (i >= 3 or r["fit"] == FIT)
            and materials(r, b) == common,
            "Changed source weights, selected words or levels",
        )
        revisions.append(build["commit"])
    ev.check(
        len(set(revisions)) == 5 and revisions[-1] == revisions[-2],
        "Changed build count",
    )
    return {
        "commits": revisions,
        "words": common,
        "levels": ev.fingerprint(fit["grids"][str(b)]),
        "expert_bytes": sum(
            a["stores"][f"packed{b}"]["bytes"] for a in rows[0]["matrices"]
        ),
        **answers(rows, b),
        **teacher(*rows[3:]),
    }


def summary(root, history=None):
    fit = read_data(root, "lane-fit/result")
    ev.check(fit["verified"] == FIT, "Changed fitted tables")
    runs = {str(b): measure(root, b, fit) for b in PINS}
    x, y = runs.values()
    ev.check(
        x["commits"] == y["commits"]
        and x["words"]["input"] == y["words"]["input"]
        and all(x["words"][k] != y["words"][k] for k in ("canonical", "packed")),
        "Incorrect pairing across widths",
    )
    revs = list(dict.fromkeys(x["commits"]))
    if history is None:
        history = {v: read_ptx(v) for v in revs}
    ev.check(list(history) == revs, "Changed revision order")
    for v in history.values():
        ev.sha(v["ptx"])
        ev.check(set(v["entries"]) == set(SYMBOLS), "Incomplete PTX entries")
        for h in v["entries"].values():
            ev.sha(h)
    ev.check(
        ev.fingerprint(history)
        == "b0ec353f45ea4e3c7e1e4fe0914810541970b496eff662c9eec178d34744cd30",
        "Unrecognized PTX ledger",
    )
    counts = {
        sym: len({v["entries"][sym] for v in history.values()}) for sym in SYMBOLS
    }
    ev.check(all(counts[k] == 1 for k in ENCODER), "Different encoder instructions")
    return {
        "models": runs,
        "history": history,
        "unique_ptx": len({v["ptx"] for v in history.values()}),
        "distinct_bodies": counts,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and not a.git:
        p.error("--write requires historical PTX via --git")
    path = a.inputs / REPORT
    data = summary(a.inputs, None if a.git else ev.read(path)["history"])
    if a.write:
        path.write_text(json.dumps(data, indent=2) + "\n")
    ev.check(
        ev.fingerprint(data) == ev.fingerprint(ev.read(path)),
        "Stale cross-build report",
    )
    print(
        "Matched 80 matrices in each of six conversions at both widths",
        data["distinct_bodies"],
    )


if __name__ == "__main__":
    main()
