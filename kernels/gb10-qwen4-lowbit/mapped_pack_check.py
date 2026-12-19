"""Audit mapped expert packing and its fresh-process 40-layer comparisons."""

import argparse
import json
from pathlib import Path

import evidence as ev
import mapped_grams_check as prior
import retrieval_check
import search_check

SOURCES = prior.SOURCES | {"mapped_pack_check.py", "mapped_pack_run.py"}
OUT = ev.OUT.parent / "mapped-pack"
ORDER = prior.ORDER
control = prior.control


def options(i):
    return {
        "dense": "extended",
        "rust_pack": True,
        "mapped_grams": True,
        "mapped_pack": ORDER[i] == "B",
    }


def audit(d, i, refs, git):
    ev.check(d["options"]["mapped_pack"] is (ORDER[i] == "B"), "Wrong expert reader")
    return prior.validate(d, i, refs, git, options(i), SOURCES)


def expected(packed):
    v = packed["verification"]
    parts = v["segments"][-248:-128]
    expected = []
    start = 0
    for i, (size, count) in enumerate(v["tables"][-81:-1]):
        chunk = parts[start : start + count]
        start += count
        key = "down_proj" if i % 2 else "gate_up_proj"
        ev.check(
            size == 2 ** (28 if i % 2 else 29)
            and count == (1 if i % 2 else 2)
            and len(chunk) == count
            and all(f[0] == 1 << 28 for f in chunk),
            "Different expert order or piece size",
        )
        expected.append(
            {
                "key": prior.old.PREFIX + f"{i // 2}.mlp.experts.{key}",
                "elements": size,
                "pieces": count,
                "literals": sum(r[2] for r in chunk),
            }
        )
    ev.check(start == 120 and len(expected) == 80, "Missing experts")
    return expected


def verify(d, refs, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["packed"] == ev.fingerprint(refs[2])
        and d["depth"] == 4
        and d["options"] == options(1)
        and d["bytes"] == prior.packed_sizes(refs[2], True)
        and d["tables"] == 353
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Missing verifier controls",
    )
    words = 0
    for event, ref in zip(d["experts"], expected(refs[2]), strict=True):
        ev.check(
            event["identity"] == ref
            and event["torch"] == event["rust"]
            and set(event["rust"]) == set(prior.old.FIELDS)
            and event["checkpoint"] == event["reconstructed"],
            "Changed expert mapping or literal bytes",
        )
        ev.sha(event["checkpoint"])
        for v in event["rust"].values():
            ev.sha(v)
        words += ref["elements"]
    ev.check(words == 32_212_254_720, "Incomplete BF16 expert coverage")
    return words


def args(parser):
    prior.old.scan.COMMON.q.args(parser)
    parser.add_argument("--scan", type=Path, default=prior.old.scan.OUT)
    parser.add_argument("--packed", type=Path, default=prior.old.OUT)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    refs = control(a)
    proof = ev.read(a.folder / "verify.json")
    print("expert BF16 words", verify(proof, refs, a.git))
    rows = []
    for i in range(len(ORDER)):
        d = ev.read(a.folder / f"{i}.json")
        ev.check(d["build"] == proof["build"], "Different packages")
        rows.append(audit(d, i, refs, a.git))
    data = prior.summary(rows)
    out = a.folder / "summary.json"
    raw = json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        out.write_text(raw)
    ev.check(out.read_text() == raw, "Stale mapped expert report")
    for k in ("load_s", "first_token_s", "six_s", "peak_gib"):
        print(k, data[k])


if __name__ == "__main__":
    main()
