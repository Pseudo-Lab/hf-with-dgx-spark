"""Verify signed CLI conversion, actual portable bytes and cold-process reloads."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import evidence as ev
import new_subjects as sample
import retrieval_check
import search_check
import subject_check as subjects

ARM = {"sign31": "parity", "walsh84": "packet"}
PHASES = ("convert", "reload")
OUT = sample.OUT.parent / "signed-cache"
SELECT = tuple(range(0, sample.COUNT, 20))
PREFIX = "model.language_model.layers."
GRAMS = PREFIX + "1.ple.ple_embedding.ngram_embedding."
MOD = "torch-ext/gb10_qwen4_lowbit/"
BOOK = MOD + "signed_levels.py"
SOURCES = subjects.SOURCES | {
    "signed_cache_run.py",
    "signed_cache_check.py",
    "generate.py",
    *(
        MOD + x + ".py"
        for x in (
            "__init__",
            "signed_tables",
            "signed_levels",
            "cache",
            "model",
            "checks",
            "lane_tables",
            "nested",
            "trellis",
            "table_fit",
            "survivor",
            "embedding",
            "loader",
            "packing",
            "kernels",
            "lanes",
        )
    ),
}


def command():
    return [
        "--jsonl",
        "--prompt-ids",
        "--max-new-tokens",
        str(sample.LIMIT),
        "--capacity",
        str(sample.CAPACITY),
        "--rust-int8-mtp7",
        "--series-suffix",
        "--mtp-thresholds",
        "0.33",
        "0.60",
        "--draft-ko-prefix",
        "65536",
        "--rust-shortlist",
    ]


def levels(inputs, profile):
    if profile == "sign31":
        levels = ev.read(inputs / "sign128-fit/fit.json")["sets"]["sign1283"]["levels"]
    else:
        s = ev.read(inputs / "radix-fit/fit.json")["sets"]["84"]
        levels = s["trials"][s["winner"]]["levels"]
    return levels


def book_hash(profile, rows):
    """Rebuild the transposed lookup and sign masks using only Python integers."""
    parity = profile == "sign31"
    ev.check(profile in ARM and len(rows) == 128, "Wrong table height")
    raw = bytearray()
    for t in range(0, 128, 2):
        v = rows[t]
        ev.check(
            len(v) == (8 if parity else 4)
            and all(type(x) is int and 0 <= x < 65536 for x in v)
            and rows[t + 1] == [x ^ 32768 for x in v],
            "Expected BF16 mirror pairs",
        )
        if not parity:
            ev.check(t < 84 or rows[t] == rows[t % 16], "Changed packet padding")
            v = v * 2
        raw.extend(x & 255 for x in v)
        raw.extend(x >> 8 for x in v)
        for u in (t, t + 1):
            if parity:
                flags = [u & 1] + [(u & 1) ^ ((u >> j) & 1) for j in range(1, 7)]
                flags.append(sum(flags) % 2)
            else:
                flags = [(u & 1) ^ (((u >> 1) & j).bit_count() % 2) for j in range(8)]
            raw.extend(x << 7 for x in flags)
    ev.check(len(raw) == 2048, "Expected 2 KiB")
    return hashlib.sha256(raw).hexdigest()


def frozen(inputs, profile):
    v = levels(inputs, profile)
    tree = ast.parse((ev.HERE / BOOK).read_text())
    data = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == profile.upper()
    ]
    need = 64 if profile == "sign31" else 42
    ev.check(
        len(data) == 1 and [list(r) for r in data[0]] == v[: 2 * need : 2],
        "The packaged constants differ from the weight-only fit",
    )
    return book_hash(profile, v)


def experts(source, profile):
    target = {}
    for layer, side, _, _, digest in subjects.payload(source, ARM[profile]):
        attr = {"gate_up_proj": "up", "down_proj": "down"}[side]
        target[f"{PREFIX}{layer}.mlp.experts.{attr}"] = digest
    ev.check(len(target) == 80, "Missing expert bytes")
    return target


def anchor(inputs, profile, git):
    arm = ARM[profile]
    source = subjects.anchor(inputs, arm)
    baseline = ev.read(inputs / "new-subjects" / (arm + ".json"))
    items = sample.validate(ev.read(sample.PLAN))
    subjects.audit(baseline, inputs, arm, items, git)
    return source, baseline


def trace(row):
    return [row[k] for k in ("input", "output", "tokens", "eos")]


def check_rows(d, baseline):
    ref = [baseline["proof"][j] for j in SELECT]
    ev.check(
        d["rows"] == [trace(row) for row in ref]
        and d["proof"] == [ev.fingerprint(row) for row in ref],
        "CLI, logits or final cache differ",
    )
    return sum(row["tokens"] for row in ref)


def identity(d, inputs, source, baseline, profile):
    ev.check(
        d["selection"] == sample.DIGEST
        and d["original"] == baseline["verified"]
        and d["reference_file"] == source["source"]
        and d["anchor"] == source["verified"],
        "Changed comparison",
    )
    ev.check(
        d["book"] == frozen(inputs, profile)
        and d["experts"] == experts(source, profile),
        "Different expert bytes or table",
    )
    expected = [s["packed"] for s in source["shards"]] if profile == "walsh84" else None
    ev.check(d["grams"] == expected, "Changed PLE grid")
    ev.check(
        d["bytes"] == baseline["model_bytes"]
        and d["bytes"] <= d["peak"]
        and 8 < d["file_bytes"] - d["bytes"] <= 2**20
        and d["mode"] == 0o600
        and d["tensors"] == 160 + d["common"] + (4 if expected else 0)
        and d["tensors"] == 1667,
        "Unexpected portable model",
    )
    for k in ("state", "file", "other"):
        ev.sha(d[k])
    ev.check(
        d["decode"] == subjects.expected_graphs(ARM[profile]), "Changed graph captures"
    )


def audit(d, inputs, source, baseline, profile, phase, git):
    retrieval_check.provenance(
        d,
        ev.read(inputs / "lowbit/reference.json"),
        SOURCES,
        git,
        builds=search_check.BUILDS,
    )
    ev.check(
        d["profile"] == profile and d["phase"] == phase and d["options"] == command(),
        "Wrong command",
    )
    for name in (
        "bytes",
        "common",
        "file_bytes",
        "peak",
        "prepare_ns",
        "tensors",
        "mode",
    ):
        ev.check(type(d[name]) is int and d[name] > 0, "Invalid " + name)
    ev.check(
        type(d["save_ns"]) is int
        and (
            (0 < d["save_ns"] < d["prepare_ns"])
            if phase == "convert"
            else d["save_ns"] == 0
        ),
        "Wrong conversion timer",
    )
    identity(d, inputs, source, baseline, profile)
    return check_rows(d, baseline)


def result(folder, inputs, git):
    summary = {}
    build = None
    for profile in ARM:
        source, baseline = anchor(inputs, profile, git)
        both = []
        for phase in PHASES:
            d = ev.read(folder / f"{profile}-{phase}.json")
            n = audit(d, inputs, source, baseline, profile, phase, git)
            if build is None:
                build = (d["sources"], d["build"])
            ev.check((d["sources"], d["build"]) == build, "Mismatched binaries")
            both.append(d)
        a, b = both
        for k in ("state", "file", "other", "file_bytes", "common", "rows", "proof"):
            ev.check(a[k] == b[k], "Round trip changed " + k)
        summary[profile] = {
            "answers": len(SELECT),
            "tokens": n,
            "logits": ev.V * n,
            "bytes": d["bytes"],
            "file_bytes": d["file_bytes"],
            "convert_ns": a["prepare_ns"] - a["save_ns"],
            "save_ns": a["save_ns"],
            "load_ns": b["prepare_ns"],
            "peaks": [z["peak"] for z in both],
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    s = result(a.folder, a.inputs, a.git)
    out = a.folder / "summary.json"
    if a.write:
        out.write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(out) == s, "Stale signed-cache summary")
    print(json.dumps(s))
