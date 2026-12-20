"""Build a local two-model view using only row identities and equality classes."""

import argparse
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
    return {"saved": before - after, "profiles": profiles}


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


def collect():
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
    return {"cases": cases, "runs": runs, "parameters": PARAMETERS, "revision": REV}


def build(path, *, write=False):
    dataset = collect()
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
