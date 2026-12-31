"""Audit DGPP's single-GB10 Qwen4 campaign. No third-party code is imported."""

import argparse
import ast
import hashlib
import math
import statistics
from pathlib import Path

import evidence as ev

DOCS = "1d6f36369c654f3bad2c228186f3a15b54274cd1"
MEASURE = "8ac256def4460ac3bb4bdf23da7eb61b892a2d30"
SOURCE = {
    "Qwen4-35B-A3B-FP8.md": "799a35669b5785d68d320e26c8ab3a9a05e8fe7d7402d716eb409011c25f7c41",
    "README.md": "c1e7550f53279fdb9a7f04508d78b7cf9dfd25e38a799f1d4e22fc65c4bd4f2c",
    "benchmarks.md": "f534768b1a2668f6d9c799864333cffea887ade1b1798348bc91a4da00c4b327",
    "serve_campaign.py": "f1ff6bb876b4c0b4f1645bd28c342d7b504f02811cdbae07ddeadb5a8531cea0",
    "serve_load.py": "14a1d09a0eb8260a6781daf7639f59358c99f77b60f5921f252e1ba40a5feff3",
}
CASES = ("prose", "code", "json", "math", "chat")
MODEL = "Qwen4-35B-A3B FP8"
LAYOUT = "FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2"
OUTPUT = ev.OUT.parent / "dgpp.json"
EXPECTED = "d3d0e142ac5b702707746f76dc9334ac18242f028df0a3399e04e94b5d1e495b"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(folder, name):
    data = (folder / name).read_bytes()
    ev.check(digest(data) == SOURCE[name], "Unexpected peer file " + name)
    return data.decode("utf-8")


def prompts(folder):
    module = ast.parse(read(folder, "serve_load.py"))
    values = [
        ast.literal_eval(n.value)
        for n in module.body
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "PROMPTS"
    ]
    ev.check(
        len(values) == 1
        and type(values[0]) is list
        and len(values[0]) == len(set(values[0])) == 8,
        "Isolation panel changed",
    )
    return values[0]


def encode(folder, tok):
    out = []
    for p in prompts(folder):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        ev.check(
            0 < len(ids) <= 256 and all(type(i) is int and 0 <= i < ev.V for i in ids),
            "Invalid chat IDs",
        )
        out.append(ids)
    return out


def rates(cell):
    a, b = map(float, cell.replace("–", "-").split("-"))
    ev.check(0 < a <= b < 10000, "Unordered throughput range")
    return [a, b]


def cols(text, n):
    raw = text.splitlines()[n - 1]
    ev.check(raw.startswith("|") and raw.endswith("|"), "Missing row")
    return [r.strip() for r in raw[1:-1].split("|")]


def collect(folder):
    table = read(folder, "benchmarks.md")
    readme = read(folder, "README.md")
    card = read(folder, "Qwen4-35B-A3B-FP8.md")
    driver = read(folder, "serve_campaign.py")
    check = ev.check
    check(
        cols(table, 32)[0] == MODEL and MEASURE[:8] in cols(table, 32)[2],
        "Wrong measurement revision",
    )
    check(
        "source of truth" in readme
        and "not been compared" in card
        and "15 greedy transcripts" in card,
        "Changed comparison scope",
    )
    check(
        '"--max-tokens", "256"' in driver.splitlines()[252]
        and '"--isolation", str(slots)' in driver.splitlines()[253],
        "Different isolation rule",
    )

    def row(n, width):
        items = cols(table, n)
        check(
            items[:3] == [MODEL, "1", LAYOUT] and len(items) == width + 3,
            "Different deployment",
        )
        return items[3:]

    decode = row(297, 5)
    wall = row(410, 4)
    short = cols(readme, 71)
    check(short[:2] == [MODEL, "1"] and len(short) == 5, "Wrong overview")
    check(row(532, 7)[:3] == ["8", "1,048,576", "fp8"], "Unexpected pool")
    mode = row(752, 6)
    check(
        mode[0] == "MTP2" and mode[3] == decode[0] and mode[-1] == "Not swept",
        "MTP mode mismatch",
    )
    grades = row(941, 5)
    check(
        row(1058, 3) == ["9/9", "5/5 classes", "different"],
        "Different isolation outcome",
    )
    check(grades[3:] == ["5", "3 (2 pass)"], "Retry policy changed")
    return {
        "docs": DOCS,
        "measured": MEASURE,
        "files": SOURCE,
        "layout": LAYOUT,
        "concurrency": [1, 2, 4, 8],
        "decode": list(map(rates, decode[:4])),
        "wall": list(map(rates, wall)),
        "cold_seconds": [float(row(341, 2)[1]), *map(float, decode[-1].split(" / "))],
        "overview": [rates(s) for s in short[2:4]],
        "categories": dict(zip(CASES, map(float, row(706, 5)), strict=True)),
        "modes": list(map(rates, mode[1:5])),
        "grades": [list(map(int, s.split("/"))) for s in grades[:3]],
        "api_checks": 9,
        "plain_default_classes": 5,
        "isolation": "different",
        "prompts": [digest(p.encode()) for p in prompts(folder)],
        "repetitions": 3,
        "limit": 256,
    }


def local(folder, ckpt):
    from transformers import AutoTokenizer

    path = ckpt / "tokenizer-compat"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = encode(folder, tok)
    return {
        "local": [{"tokens": len(row), "sha256": ev.fingerprint(row)} for row in ids],
        "tokenizer": digest((path / "tokenizer.json").read_bytes()),
        "template": digest((path / "chat_template.jinja").read_bytes()),
    }


def summary(d):
    ev.check(
        set(d["categories"]) == set(CASES)
        and d["limit"] == 256
        and d["repetitions"] == 3,
        "Different protocol",
    )
    c = [d["categories"][k] for k in CASES]
    limits = [min(c), max(c)]
    ev.check(
        d["decode"][0] == d["modes"][2] == limits, "Inconsistent published C1 ranges"
    )
    ev.check(
        len(d["prompts"]) == len(set(d["prompts"])) == len(d["local"]) == 8
        and all(0 < i["tokens"] <= 256 for i in d["local"]),
        "Missing prompts",
    )
    for k in d["local"]:
        ev.sha(k["sha256"])
    ev.check(
        d["concurrency"] == [1, 2, 4, 8] and len(d["decode"]) == len(d["wall"]) == 4,
        "Changed load",
    )
    for u in d["wall"] + d["decode"]:
        ev.check(
            len(u) == 2 and 0 < u[0] <= u[1] and math.isfinite(u[1]), "Reversed range"
        )
    ev.check(
        [n for _, n in d["grades"]] == [164, 300, 100]
        and all(0 <= k <= n for k, n in d["grades"]),
        "Invalid quality panel",
    )
    return {
        "class_mean": statistics.fmean(c),
        "class_harmonic": statistics.harmonic_mean(c),
        "c1_mtp2_vs_plain_bounds": [
            limits[0] / d["modes"][0][1],
            limits[1] / d["modes"][0][0],
        ],
        "overview_matches_rounded_c8": d["overview"][1]
        == [round(v) for v in d["decode"][-1]],
        "grade_percent": [100 * k / n for k, n in d["grades"]],
        "prompt_lengths": [v["tokens"] for v in d["local"]],
    }


def audit(d):
    ev.check(
        ev.fingerprint(d) == EXPECTED, "Different DGPP records or benchmark inputs"
    )
    return summary(d)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--peer",
        type=Path,
        help="Local directory containing the five pinned source files",
    )
    cli.add_argument(
        "--root", type=Path, help="Local BF16 checkpoint for retokenization"
    )
    cli.add_argument("--file", type=Path, default=OUTPUT)
    a = cli.parse_args()
    if a.root and not a.peer:
        cli.error("--root requires --peer")
    d = ev.read(a.file)
    report = audit(d["records"])
    ev.check(d["analysis"] == report, "Stale summary")
    if a.peer:
        extracted = collect(a.peer)
        if a.root:
            extracted.update(local(a.peer, a.root))
        ev.check(
            all(v == d["records"][k] for k, v in extracted.items()),
            "Changed pinned sources",
        )
    print("DGPP one Spark", report)


if __name__ == "__main__":
    main()
