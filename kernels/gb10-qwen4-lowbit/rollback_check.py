"""Replay the exact acceptance plan and compare each branch to Transformers on CPU."""

import argparse
import json
from pathlib import Path

import evidence as ev
import greedy_check
import limits_check
import retrieval_check
import search_check

SOURCES = {
    "accuracy.py",
    "accelerated.py",
    "record.py",
    "study.py",
    "boundary.py",
    "limits_check.py",
    "greedy_run.py",
    "greedy_check.py",
    "retrieval_check.py",
    "search_check.py",
    "rollback_run.py",
    "rollback_check.py",
    "evidence.py",
}
CASES = (1, 18, 19)
CONFIG = {
    "profile": "lossless-plus",
    "rust_qkv": True,
    "rust_experts": True,
    "screen_bits": 4,
    "prefill_bytes": 3196059648,
    "capacity": 2048,
    "mtp_bits": [8, 4],
    "depth": 7,
    "fixed": True,
}
EOS = (248044, 248046)


def plans(index):
    """Every possible rejection point and a fully correct proposal at each width."""
    _, count = limits_check.CASES[index]
    for width in range(2, min(count, 9)):
        for hits in range(width):
            for suffix in ("full",) if hits == width - 1 else ("wrong", "eos"):
                yield width, hits, suffix


def poison(gold, width, hits, suffix):
    """A known-good prefix followed by a wholly invalid continuation for this test."""
    good = gold[1:width]
    ev.check(
        len(good) == width - 1
        and 0 <= hits < width
        and not set(gold).intersection(EOS),
        "Bad fixture",
    )
    if hits == width - 1:
        ev.check(suffix == "full", "Expected a correct proposal")
        return good
    ev.check(suffix in ("wrong", "eos"), "Expected a corrupted suffix")
    return good[:hits] + [
        EOS[(j + width + hits) % 2] if suffix == "eos" else (token + 3571 + j) % 248000
        for j, token in enumerate(good[hits:])
    ]


def schedule(count, width, hits):
    """One correction or bonus per block. Remaining drafts are deliberately correct."""
    checks = [width - 1]
    accepts = [hits]
    room = count - 1 - (hits + 1)
    while room >= 2:
        step = min(room, 8)
        checks.append(step - 1)
        accepts.append(step - 1)
        room -= step
    ev.check(0 <= room <= 1, "Position past the request")
    return {"checked": checks, "accepted": accepts, "single": room}


def expected(gold, index, width, hits, suffix):
    schedule_row = schedule(gold["output"], width, hits)
    slots = sum(1 + n for n in schedule_row["checked"]) + schedule_row["single"]
    return {
        "case": index,
        "width": width,
        "hits": hits,
        "suffix": suffix,
        "path": schedule_row,
        "projected": slots,
        "eos_ids": [EOS[(j + width + hits) % 2] for j in range(width - hits - 1)]
        if suffix == "eos"
        else [],
        **greedy_check.boundary_record(gold),
    }


def audit(data, reference, *, git):
    limits_check.audit(reference)
    retrieval_check.provenance(
        data, reference, SOURCES, git, builds=search_check.BUILDS
    )
    ev.check(
        len({v["kernel"]["commit"] for v in data["build"].values()}) == 1,
        "Mixed builds",
    )
    ev.check(
        data["config"] == CONFIG and data["control"] == reference["verified"],
        "Changed setup",
    )
    cases = reference["cases"]
    ev.check(
        data["restored"] == [ev.fingerprint(cases[i]) for i in CASES],
        "Changed normal behavior",
    )
    plan = [expected(cases[i], i, *p) for i in CASES for p in plans(i)]
    ev.check(data["rows"] == plan, "Wrong speculative history, logits, tokens or cache")
    total = sum(cases[x["case"]]["output"] for x in plan)
    return {
        "pairs": len(plan),
        "correct": sum(x["suffix"] == "full" for x in plan),
        "wrong": sum(x["suffix"] == "wrong" for x in plan),
        "eos": sum(x["suffix"] == "eos" for x in plan),
        "positions_per_path": total,
        "raw_logits": total * ev.V,
        "id_only_rows": sum(x["projected"] for x in plan),
        "discarded_per_path": sum(x["width"] - 1 - x["hits"] for x in plan),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "file", nargs="?", type=Path, default=ev.OUT.parent / "rollback.json"
    )
    p.add_argument(
        "--reference", type=Path, default=ev.OUT.parent / "boundary" / "reference.json"
    )
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            audit(ev.read(a.file), ev.read(a.reference), git=a.git), sort_keys=True
        )
    )
