"""Answer-level sensitivity to up, down, both and cumulative expert swaps."""

import argparse
import json
from collections import Counter
from pathlib import Path

import addition
import arithmetic_swap_check as swap
import evidence as ev
import retrieval_check
import search_check

OUT = swap.OUT.parent / "arithmetic-answer"
SOURCES = swap.SOURCES | {
    "addition.py",
    "arithmetic_answer_check.py",
    "arithmetic_answer_run.py",
}
LIMIT = swap.arithmetic.example.LIMIT


def options(p):
    swap.options(p)
    p.add_argument("--prior-swap", type=Path, default=swap.OUT)


def controls(a):
    refs = swap.controls(a)
    previous = ev.read(a.prior_swap / "result.json")
    summary = swap.audit(previous, refs, a.git)
    ev.check(summary == ev.read(a.prior_swap / "summary.json"), "Different swap panel")
    same = sum(1 << i for i, k in enumerate(swap.NAMES) if k not in summary["changed"])
    return refs, previous, same, swap.masks(same)


def endpoints(rows, refs):
    for tag, mask in zip(swap.MODELS, (0, swap.ALL), strict=True):
        expected = refs[tag]["serial"][33]
        entry = rows[swap.label(mask)]
        ev.check(
            all(entry[k] == expected[k] for k in ("ids", "text", "proof")),
            "Endpoint answer, logits or cache changed",
        )


def score(row):
    text = row["text"]
    ids = row["ids"]
    eos = row["proof"]["eos"]
    strict = eos and ids[:-1] == [21, 17]
    ev.check(isinstance(text, str) and (not strict or text == "62"), "Exact digit text")
    number = addition.number(43, 19, text, eos)
    if strict:
        return "strict"
    if number is None:
        return "unparsed"
    return "expression" if number == 62 else "wrong"


def answer(row, first):
    ids, proof = row["ids"], row["proof"]
    ev.check(
        0 < len(ids) == proof["tokens"] <= LIMIT
        and ids[0] == row["id"] == first["id"]
        and row["first_sha256"] == first["digest"]
        and all(type(i) is int and 0 <= i < ev.V for i in ids)
        and not any(i in ev.EOS for i in ids[:-1])
        and proof["eos"] is (ids[-1] in ev.EOS)
        and (proof["eos"] or len(ids) == LIMIT)
        and proof["output"] == swap.arithmetic.digest(ids),
        "Invalid first logits, IDs or EOS",
    )
    ev.sha(proof["logits"])
    ev.cache_size(proof["cache"], swap.arithmetic.LENGTH + len(ids) - 1)
    return score(row)


def counts(items):
    frequencies = Counter(map(score, items))
    return {
        **{
            key: frequencies[key]
            for key in ("strict", "expression", "wrong", "unparsed")
        },
        "n": len(items),
        "ended": sum(v["proof"]["eos"] for v in items),
        "tokens": sum(len(v["ids"]) for v in items),
        "texts": len({v["text"] for v in items}),
    }


def group(base, items):
    return {
        **counts(list(items.values())),
        "changed_first": [k for k, v in items.items() if v["id"] != base["id"]],
        "changed_ids": [k for k, v in items.items() if v["ids"] != base["ids"]],
        "changed_later": [
            k
            for k, v in items.items()
            if v["id"] == base["id"] and v["ids"] != base["ids"]
        ],
        "correct": [
            k for k, v in items.items() if score(v) in ("strict", "expression")
        ],
    }


def audit(d, prior, git):
    refs, previous, same, order = prior
    retrieval_check.provenance(d, previous, SOURCES, git, builds=search_check.BUILDS)
    rows = d["rows"]
    ev.check(
        d["target"] == 43
        and d["limit"] == LIMIT
        and d["previous"] == previous["verified"]
        and 0 < d["peak"] < 90 * (1 << 30)
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and list(rows) == list(order)
        and len(rows) == 470
        and d["restored"] == rows[swap.label(0)],
        "Missing sweep or restoration",
    )
    endpoints(rows, refs)
    effective = {}
    for k, v in rows.items():
        answer(v, previous["rows"]["43"][k])
        weights = int(k, 16) & ~same
        ev.check(
            v == effective.setdefault(weights, v),
            "Equivalent projections changed result",
        )
    result = {
        "all": counts(list(rows.values())),
        "unique_weights": counts(list(effective.values())),
    }
    for tag, mask in zip(swap.MODELS, (0, swap.ALL), strict=True):
        base = rows[swap.label(mask)]
        single = {
            k: rows[swap.label(mask ^ (1 << j))]
            for j, k in enumerate(swap.NAMES)
            if not (same >> j) & 1
        }
        layer = {
            str(i): rows[swap.label(mask ^ (3 << (2 * i)))]
            for i in range(40)
            if ((same >> (2 * i)) & 3) != 3
        }
        result[tag] = {"single": group(base, single), "layer": group(base, layer)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), controls(a), a.git)
    dest = a.folder / "summary.json"
    if a.write:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dest) == result, "Changed completion summary")
    print(result["all"])


if __name__ == "__main__":
    main()
