"""Build a local two-model view using only row identities and equality classes."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "gb10-01"
HTML = BASE / "quant-choices.html"
TAG = '<script id="runs" type="application/json">'
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PARAMETERS = 55_964_637_040
PAIR = {
    "pair": ("두 값 복원", 2.5),
    "same": ("위치 무관", 2.5),
    "walsh": ("위치별 부호", 2.5),
    "sign128": ("짝수 패리티", 2.875),
    "walsh128": ("확장 Walsh", 2.875),
    "cross128": ("교차 초기화", 2.875),
}
SUBJECT = {
    "Computer-Science": "컴퓨터과학",
    "Information-Technology": "정보기술",
    "Education": "교육학",
    "korean-history": "한국사",
    "math": "수학",
}
TASK = {"kmmlu": "KMMLU", "ko": "수학 · 한국어", "en": "수학 · 영어"}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(f):
    return json.loads((DATA / (f + ".json")).read_bytes())


def digest(x):
    require(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x), "Expected SHA-256")
    return x


def base_rows(answers):
    out = []
    seen = set()
    for r in answers:
        task = r["task"]
        row = r["row"]
        subject = r["subject"]
        key = (task, subject, row)
        require(key not in seen and type(row) is int and row >= 0, "Ambiguous input")
        seen.add(key)
        if task == "kmmlu":
            name = SUBJECT[subject]
        else:
            require(subject == "arithmetic", "Unexpected task")
            name = TASK[task]
        out.append([task, name, row])
    require(
        Counter(v[0] for v in out) == {"kmmlu": 250, "ko": 100, "en": 100},
        "Unexpected sample",
    )
    require(
        {x[2] for x in out if x[0] == "ko"} == {x[2] for x in out if x[0] == "en"},
        "Unpaired math",
    )
    return out


def encode(ref, rows, registry):
    require(len(ref) == len(rows) == len(registry) == 450, "Missing rows")
    result = []
    for a, b, (streams, logits) in zip(ref, rows, registry, strict=True):
        for k in ("row", "subject", "task", "ids_sha256"):
            require(a[k] == b[k], "Wrong item")
        digest(b["ids_sha256"])
        correct, length, eos = b["correct"], b["length"], b["eos"]
        require(
            type(correct) is bool
            and type(eos) is bool
            and type(length) is int
            and length > 0,
            "Invalid result",
        )
        seq = digest(b["output_sha256"])
        scores = digest(b["logits_sha256"])
        identity = (length, eos, correct)
        idx, attrs = streams.setdefault(seq, (len(streams), identity))
        require(attrs == identity, "Different scoring or length for identical IDs")
        j = logits.setdefault(scores, len(logits))
        result.append([idx, j, int(correct), length, int(eos)])
    return result


def comparison(summary, bits):
    left, right = "wide" + str(bits), "packed" + str(bits)
    before, after = (summary["storage"][key]["bytes"] for key in (left, right))
    require(
        type(before) is int and type(after) is int and before > after > 0,
        "Storage order",
    )
    return {"saved": before - after, "profiles": profiles(summary, left, right)}


def profiles(summary, left, right):
    profiles = {}
    for extent in ("both", "short", "code"):
        profiles[extent] = {}
        for metric in ("all", "decode"):
            a, b = (summary["rates"][key][extent][metric] for key in (left, right))
            ratios = summary["speedup"][extent]
            r = ratios[metric]
            pairs = ratios[metric + "_pairs"]
            require(
                len(pairs) == 2
                and all(
                    type(v) in (float, int) and math.isfinite(v) and v > 0
                    for v in (a, b, r, *pairs)
                ),
                "Invalid rates",
            )
            require(
                math.isclose(r, b / a, rel_tol=1e-12)
                and min(pairs) - 1e-12 <= r <= max(pairs) + 1e-12,
                "Changed timing ratio",
            )
            profiles[extent][metric] = [a, b, r, *pairs]
    return profiles


def experiment(kind, b):
    name, bits = PAIR[kind]
    folder = kind + "-model/"
    source = folder + "model" + str(b)
    model = read(source)
    summary = read(folder + "summary" + str(b))
    require(
        model["revision"] == REV
        and model["bits"] == b
        and model.get("scheme", "pair") == summary.get("scheme", "pair") == kind,
        "Wrong model",
    )
    wide, pack = model["passes"][:2]
    tag = "packed" + str(b)
    require(
        pack["mode"] == tag
        and wide["mode"] == "wide" + str(b)
        and wide["answers"] == pack["answers"],
        "Different packed answers",
    )
    for i, v in enumerate(pack["answers"]):
        require(v["index"] == i, "Changed position")
    rows = [z["result"] for z in pack["answers"]]
    require(summary["tokens"] == sum(r["length"] for r in rows), "Wrong token count")
    data = summary["storage"][tag]
    mass = pack["bytes"]
    require(
        type(mass) is int
        and mass > 0
        and mass == data["bytes"]
        and data["bits"] == 8 * mass / PARAMETERS,
        "Changed allocation",
    )
    speed = summary["rates"][tag]["both"]
    require(
        all(math.isfinite(speed[x]) and speed[x] > 0 for x in ("all", "decode")),
        "Invalid rates",
    )
    return {
        "key": kind + str(b),
        "name": name,
        "width": bits + b - 2,
        "bytes": mass,
        "all": speed["all"],
        "decode": speed["decode"],
        "path": source,
        "compare": comparison(summary, b),
        **(
            {"repeat": comparison(read("sign128-repeat/summary3"), 3)}
            if kind == "sign128" and b == 3
            else {}
        ),
    }, rows


def repair_data(limit, table, direct, summary):
    """Show storage and execution costs separately for the two correction formats."""
    require(type(limit) is int and limit in (320, 2048), "Bad repair budget")
    for data, role in ((table, "table"), (direct, "literal")):
        require(
            data["revision"] == REV
            and data["role"] == role
            and data["limit"] == limit
            and data["bits"] == 3,
            "Wrong repair study",
        )
    control, ordinary, packed, again, reverse, base = table["passes"]
    (lhs,) = direct["passes"]
    require(
        [r["mode"] for r in (*table["passes"], lhs)]
        == [
            "control",
            "general",
            "patched",
            "patched",
            "general",
            "control",
            "literal",
        ],
        "Wrong repair timing order",
    )
    answers = packed["answers"]
    require(
        answers == lhs["answers"]
        and all(r["index"] == i for i, r in enumerate(answers)),
        "Different repair output or order",
    )
    fingerprint = hashlib.sha256(
        json.dumps(answers, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    rows = [a["result"] for a in answers]
    require(
        summary["answer_ledger"] == fingerprint
        and summary["quality"]["tokens"] == sum(r["length"] for r in rows)
        and summary["quality"]["bf16"]["correct"] == sum(r["correct"] for r in rows),
        "Changed repair answers",
    )
    allocation = summary["size"]
    stored, resident = allocation["payload"], allocation["resident"]
    require(
        type(stored) is int
        and type(resident) is int
        and 0 < stored <= resident
        and (stored == resident) == (limit == 320)
        and allocation["bits"] == 8 * stored / PARAMETERS
        and allocation["resident_bits"] == 8 * resident / PARAMETERS
        and control["bytes"] == base["bytes"] < stored
        and resident - control["bytes"] == 40 * 256 * 2 * limit * 16
        and all(r["bytes"] == resident for r in (ordinary, packed, again, reverse))
        and summary["format"]["live"] == resident
        and summary["format"]["checked_values"] == 32212254720,
        "Changed repair allocation",
    )
    dispatch = summary["dispatch"]
    require(
        dispatch["rates"]["patched"] == summary["rates"]["patched"]
        and ordinary["traces"]
        == packed["traces"]
        == again["traces"]
        == reverse["traces"],
        "Changed repair timing control",
    )
    times = dispatch["rates"]["patched"]["both"]
    return {
        "key": f"repair{limit}",
        "name": "8개씩 복원" if limit == 320 else "한 값씩 복원",
        "width": 3.875,
        "bytes": stored,
        "resident": resident,
        "all": times["all"],
        "decode": times["decode"],
        "path": f"repair-model/table-{limit}",
        "corrected": True,
        "compare": {"saved": 0, "profiles": profiles(dispatch, "general", "patched")},
    }, rows


def mixed_data(key, doc, summary, expected):
    compact = key.startswith("mix")
    ple = int(key[-1])
    width = 2.8 if compact else 2.875
    arms = doc["passes"]
    require(
        key in ("mix2", "mix3", "cross2")
        and doc["arm"] == summary["arm"] == key
        and doc["revision"] == REV
        and doc["verified"] == expected
        # "bits" denotes the 2-bit expert base. The PLE setting is arm-specific.
        and doc["bits"] == 2
        and len(doc["shards"]) == 128
        and all(
            r["shard"] == i and ("calls" in r) == (ple == 2)
            for i, r in enumerate(doc["shards"])
        )
        and len(doc["assignment"]) == 40
        and Counter(doc["assignment"])
        == ({"walsh": 8, "cross128": 32} if compact else {"cross128": 40})
        and [e["mode"] for e in arms] == ["wide2", "packed2", "packed2", "wide2"]
        and arms[0]["answers"] == arms[1]["answers"],
        "Unexpected layer or embedding assignment",
    )
    packed = arms[1]
    rows = [x["result"] for x in packed["answers"]]
    require(
        all(p["index"] == i for i, p in enumerate(packed["answers"]))
        and summary["tokens"] == sum(x["length"] for x in rows),
        "Changed input order or length",
    )
    require(
        len(rows) == 450
        and all(
            e["bytes"] == summary["storage"][e["mode"]]["bytes"]
            and summary["storage"][e["mode"]]["bpw"] == 8 * e["bytes"] / PARAMETERS
            for e in arms
        ),
        "Wrong packed size",
    )
    times = summary["rates"]["packed2"]["both"]
    return {
        "key": key,
        "name": ("혼합" if compact else "교차") + f" · PLE {ple}비트",
        "width": width,
        "pack_label": "20·23비트" if compact else "23비트",
        "bytes": packed["bytes"],
        "all": times["all"],
        "decode": times["decode"],
        "path": "mix23-model/" + key,
        "compare": comparison(summary, 2),
    }, rows


def mixed():
    d = read("mix23-model/summary")
    for k in ("mix2", "mix3", "cross2"):
        yield mixed_data(k, read("mix23-model/" + k), d["models"][k], d["runs"][k])


def additions():
    yield from mixed()
    data = read("repair-model/summary")
    for limit in (320, 2048):
        yield repair_data(
            limit,
            read(f"repair-model/table-{limit}"),
            read(f"repair-model/literal-{limit}"),
            data["studies"][str(limit)],
        )


# Five additional weight sets. Timings within a row always use the same weights.
# The third 7-bit-tag implementation has measurements for the two timing inputs only.
PACKETS = {
    "packet2": ("공통 표 · PLE 2비트", "radix-model/packet2", "wide2"),
    "packet3": ("공통 표 · PLE 3비트", "radix-model/packet3", "wide2"),
    "matrix84": ("행렬별 표 · PLE 2비트", "matrix-model/packet2", "wide2"),
    "stripe84": ("128행 배율 · PLE 2비트", "stripe-model/packet2", "direct2"),
    "dual84": ("두 표 · PLE 2비트", "dual-model/packet2", "packed2"),
}


def packet_data(key, doc, report):
    name, path, left = PACKETS[key]
    arm = path.split("/")[1]
    if path.startswith("radix-model/"):
        summary, expected = report["models"][key], report["runs"][key]
    else:
        summary, expected = report["model"], report["record"]
    right = "packet2"
    order = [left, right]
    if left == "wide2":
        order.append("packed2")
    runs = doc["passes"]
    require(
        doc["verified"] == digest(expected)
        and doc["revision"] == REV
        and doc["arm"] == summary["arm"] == arm
        and [r["mode"] for r in runs] == order + order[::-1]
        and runs[0]["answers"] == runs[1]["answers"]
        and all("answers" not in r for r in runs[2:])
        and all(r["traces"] == runs[0]["traces"] for r in runs),
        "Mismatched packet controls",
    )
    sequence = runs[1]["answers"]
    rows = [x["result"] for x in sequence]
    require(
        len(sequence) == 450
        and all(p["index"] == i for i, p in enumerate(sequence))
        and summary["tokens"] == sum(r["length"] for r in rows)
        and summary["fp32_logits"] == summary["tokens"] * 248_320,
        "Bad packet panel",
    )
    require(
        set(summary["storage"]) == set(order)
        and all(
            type(p["bytes"]) is int
            and p["bytes"] > 0
            and p["bytes"] == summary["storage"][p["mode"]]["bytes"]
            and summary["storage"][p["mode"]]["bpw"] == 8 * p["bytes"] / PARAMETERS
            for p in runs
        ),
        "Changed packet sizes",
    )
    n = runs[1]["bytes"]
    saved = runs[0]["bytes"] - n
    require(
        saved == (4_831_837_440 if left == "wide2" else 0)
        and (8 * n <= 3 * PARAMETERS) == (arm == "packet2"),
        "Wrong packet budget",
    )
    payload = {k: v for k, v in doc.items() if k != "verified"}
    checksum = hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    require(checksum == expected, "Packet fingerprint mismatch")
    a = summary["rates"][right]["both"]
    return {
        "key": key,
        "name": name,
        "width": 2.8,
        "layout": left,
        "bytes": n,
        "all": a["all"],
        "decode": a["decode"],
        "path": path,
        "compare": {"saved": saved, "profiles": profiles(summary, left, right)},
    }, rows


def packets():
    for key, (_, path, _) in PACKETS.items():
        yield packet_data(key, read(path), read(path.split("/")[0] + "/summary"))


def collect(*, extended=False, include_packets=False):
    native = read("holdout/reference")
    ref = native["results"]
    require(
        native["revision"] == REV and read("holdout/lossless-plus")["results"] == ref,
        "Unexpected control",
    )
    cases = base_rows(ref)
    registry = [({}, {}) for _ in cases]
    runs = [
        {
            "key": "ref",
            "name": "BF16 기준",
            "width": 16,
            "path": "holdout/reference",
            "rows": encode(ref, ref, registry),
        }
    ]
    for b in (2, 3):
        for family in PAIR:
            meta, rows = experiment(family, b)
            meta["rows"] = encode(ref, rows, registry)
            runs.append(meta)
    if extended:
        for meta, rows in additions():
            meta["rows"] = encode(ref, rows, registry)
            runs.append(meta)
    if include_packets:
        require(extended, "Missing earlier alternatives")
        for meta, rows in packets():
            meta["rows"] = encode(ref, rows, registry)
            runs.append(meta)
    if extended:
        require(len({r["key"] for r in runs}) == len(runs), "Repeated experiment")
    return {"cases": cases, "runs": runs, "parameters": PARAMETERS, "revision": REV}


def build(path, *, write=False):
    import quant_family

    dataset = collect(extended=True, include_packets=True)
    dataset["family"] = quant_family.audit(dataset)
    dataset["expanded"] = quant_family.expanded(dataset)
    serialized = json.dumps(
        dataset, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    require("<" not in serialized and "&" not in serialized, "Unexpected character")
    text = path.read_text()
    require(text.count(TAG) == 1, "Missing data tag")
    start, rest = text.split(TAG)
    _, end = rest.split("</script>", 1)
    updated = start + TAG + serialized + "</script>" + end
    if write:
        path.write_text(updated)
    require(updated == path.read_text(), "Run python3 -BES quant_choices.py --write")
    print(
        len(dataset["runs"]),
        "verified settings,",
        len(dataset["cases"]),
        "aligned inputs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    build(HTML, write=args.write)
