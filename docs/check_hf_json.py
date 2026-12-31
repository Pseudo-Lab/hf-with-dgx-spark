"""Account for every token of the two observed Basalt JSON answers, after inference.

This is a post-hoc check on a public deterministic schema. The response layout
and token pieces are never imported by the model, draft or timing harness.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_wide as wide
import evidence as ev

OUTPUT = "hf-json-layout.json"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
END = 248046

# Only the single-token pieces needed for these two observed outputs. Validate
# their IDs and the whole-string BPE segmentation with --tokenizer when available.
IDS = {
    **{str(n): 15 + n for n in range(10)},
    "[": 58,
    "]": 60,
    "_": 62,
    "t": 83,
    "\n": 198,
    "id": 306,
    "name": 591,
    '":': 763,
    "value": 927,
    "item": 1163,
    ',"': 1288,
    '"]': 1293,
    "true": 1802,
    "},": 2069,
    '","': 2129,
    "active": 2932,
    '":"': 3147,
    "false": 3721,
    '{"': 4754,
    "category": 5298,
    "alpha": 6918,
    "tags": 13679,
    "beta": 18549,
    "delta": 19639,
    "}]": 24634,
    "gamma": 31151,
    '":["': 35580,
    '},{"': 35607,
    '"]}': 89254,
}


def segments(mode):
    ev.check(mode in ("bf16", "w3-shared"), "Unknown target")
    lines = mode == "bf16"
    yield "head", ["[", "\n", '{"'] if lines else ["[", '{"']
    for n in range(1, 201):
        yield (
            "fields",
            [
                "id",
                '":',
                *str(n),
                ',"',
                "name",
                '":"',
                "item",
                "_",
                *str(n),
                '","',
                "category",
                '":"',
                ("alpha", "beta", "gamma", "delta")[(n - 1) % 4],
                '","',
                "value",
                '":',
                *str(7 * n),
                ',"',
                "active",
                '":',
                "false" if n % 2 else "true",
                ',"',
                "tags",
                '":["',
                "t",
                "1",
                '","',
                "t",
                "2",
            ],
        )
        if n < 200:
            yield "between", ['"]', "},", "\n", '{"'] if lines else ['"]', '},{"']
    yield "tail", ['"]}', "\n", "]"] if lines else ['"]', "}]"]


def tokenizer(path):
    ev.check(
        hashlib.sha256(path.read_bytes()).hexdigest() == TOKENIZER, "Changed tokenizer"
    )
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    ev.check(
        tok.id_to_token(END) == "<|im_end|>"
        and all(tok.decode([i]) == p for p, i in IDS.items()),
        "Unexpected token pieces",
    )
    return tok


def reconstruct(mode, proof, tok=None):
    counts = {"head": 0, "fields": 0, "between": 0, "tail": 0, "end": 1}
    pieces = []
    for key, group in segments(mode):
        counts[key] += len(group)
        pieces.extend(group)
    text = "".join(pieces)
    ids = [IDS[p] for p in pieces] + [END]
    ev.check(
        proof["eos"] is True
        and proof["tokens"] == len(ids) == sum(counts.values())
        and proof["output"] == ev.fingerprint(ids),
        "Reconstruction does not match generated IDs",
    )
    if tok is not None:
        ev.check(
            tok.encode(text, add_special_tokens=False).ids == ids[:-1]
            and tok.decode(ids, skip_special_tokens=True) == text,
            "Changed whole-answer tokenization",
        )
    score = wide.fixtures.structured(text)
    ev.check(score["complete"] and score == proof["structured"], "Incomplete answer")
    compact = json.dumps(json.loads(text), separators=(",", ":"))
    ev.check(text.replace("\n", "") == compact, "Unexpected layout")
    return {
        "ids": proof["output"],
        "tokens": len(ids),
        "parts": counts,
        "objects": score["matching"],
        "ascii_bytes": len(text.encode("ascii")),
        "newlines": text.count("\n"),
        "canonical_sha256": hashlib.sha256(compact.encode()).hexdigest(),
    }


def summarize(inputs, tok=None):
    # Recheck the underlying two-process-per-arm records, not rounded table cells.
    rates = wide.report(inputs / "hf-wide", inputs, False)
    ev.check(
        rates == ev.read(inputs / "hf-wide/summary.json"), "Changed timing summary"
    )
    profiles = {}
    for mode in ("bf16", "w3-shared"):
        rec = reconstruct(mode, wide.anchor(inputs, mode)["proof"]["struct"], tok)
        profile = rates["profiles"][mode]
        rec["objects_s"] = {
            k: profile[k]["struct_tps"] * rec["objects"] / rec["tokens"]
            for k in ("base", "wide")
        }
        profiles[mode] = rec
    a, b = profiles.values()
    ev.check(
        a["canonical_sha256"] == b["canonical_sha256"]
        and a["parts"]["fields"] == b["parts"]["fields"],
        "Different field content",
    )
    extra = a["tokens"] - b["tokens"]
    lf = a["newlines"] - b["newlines"]
    return {
        "profiles": profiles,
        "extra_tokens": extra,
        "extra_lf": lf,
        "extra_boundary_tokens": extra - lf,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument(
        "--tokenizer", type=Path, help="Local tokenizer-compat/tokenizer.json"
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    obj = summarize(a.inputs, tokenizer(a.tokenizer) if a.tokenizer else None)
    path = a.inputs / OUTPUT
    if a.write:
        path.write_text(json.dumps(obj, indent=2) + "\n")
    ev.check(
        ev.fingerprint(obj) == ev.fingerprint(ev.read(path)), "Changed JSON accounting"
    )
    print("Matched both token sequences and 200 ordered objects each.")


if __name__ == "__main__":
    main()
