"""Audit single-stream Spark profile CLI records without loading weights."""

import argparse
import math
from pathlib import Path

import evidence as ev
import retrieval_check
import search_check

FOLDER = ev.OUT.parent / "spark-profile"
SOURCES = {
    "generate.py",
    "spark_profile.py",
    "spark_profile_cli.py",
    "spark_profile_check.py",
    "gb10_memory.py",
    "record.py",
    "accuracy.py",
    "basalt_speed_check.py",
}
PINNED = {
    "bf16": (
        "linked-dense/measure.json",
        "3813208aceb81c52651d34cf8c421163072c30ab48708f3c3df1da90bd76f76c",
    ),
    "w3": (
        "linked-experts/pair.json",
        "aae92bd2e5903ff828a9ded6a729d16219a698fe1e68fb56891a866f9dc7c634",
    ),
}


SHARED = (
    "linked-indexed/pair.json",
    "1881c55bfa66cf07960e1ab3007999de3683e0ba3a9332aaa716e994b0a023d7",
)


def gold(inputs, mode):
    name, digest = SHARED if mode == "w3-shared" else PINNED[mode]
    ref = ev.read(inputs / name)
    ev.check(
        ref["verified"]
        == digest
        == ev.fingerprint({k: v for k, v in ref.items() if k != "verified"}),
        "Changed JSON baseline",
    )
    return ref


def expected(ref, mode):
    pred = ref["proof"]["struct"]
    dense = mode == "bf16"
    shared = mode == "w3-shared"
    route = (
        ref["route"]["struct"]
        if dense
        else ref["methods"]["shared" if shared else "column"]["events"]["struct"][
            "route"
        ]
    )
    _, checked, matched, _ = zip(*route["history"], strict=True)
    return {
        "engine": "stream",
        "profile": "lossless-plus" if dense else "user-cache",
        "prompt_tokens": 98,
        "prompt_ids": True,
        "eos": pred["eos"],
        "proposal_depth": 7,
        "adaptive": True,
        "screen_head": False,
        "screen_bits": None,
        "linked_qsa": True,
        "linked_state": True,
        "linked_vocab32": True,
        "linked_vocab128": True,
        "rust_mixer": True,
        "window_limit": 16,
        "expert_tile": 32,
        "attn_tile": 32,
        "paired_steps": route["paired"],
        "verification_blocks": len(checked),
        "matches": sum(matched),
        "verified_proposals": sum(checked),
        "periodic_blocks": len(route["cycles"]),
    } | (
        {"linked_bf16": True, "mapped_grams": True, "rust_pack": True}
        if dense
        else {
            **({"linked_shared": True} if shared else {}),
            "linked_experts": "column",
            "linked_layout": "quad",
            "linked_mixed": True,
            "rust_w3": True,
            "rust_int8": True,
        }
    )


def audit(d, inputs, mode, git, *, sources=SOURCES):
    ref = gold(inputs, mode)
    retrieval_check.provenance(d, ref, sources, git, builds=search_check.BUILDS)
    pred = ref["proof"]["struct"]
    ev.check(
        d["mode"] == mode
        and d["reference"] == ref["verified"]
        and d["cache"] == ref.get("source")
        and d["args"] == expected(ref, mode)
        and d["tokens"] == pred["tokens"]
        and d["output"] == pred["output"]
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Different settings or tokens",
    )
    ev.check(
        all(
            type(d[k]) is float and math.isfinite(d[k]) and d[k] > 0
            for k in ("total_seconds", "ttft_seconds", "decode_tok_s")
        )
        and d["ttft_seconds"] + (d["tokens"] - 1) / d["decode_tok_s"]
        <= d["total_seconds"] + 0.00001,
        "Invalid timing",
    )
    print(mode, d["tokens"], d["total_seconds"], d["decode_tok_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=FOLDER.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--shared",
        action="store_true",
        help="Audit the separate W3 shared-expert CLI run",
    )
    a = p.parse_args()
    if a.shared:
        audit(ev.read(a.folder / "w3-shared.json"), a.inputs, "w3-shared", a.git)
        raise SystemExit(0)
    builds = []
    for k in PINNED:
        data = ev.read(a.folder / (k + ".json"))
        audit(data, a.inputs, k, a.git)
        builds.append(data["build"])
    ev.check(builds[0] == builds[1], "Mixed CLI builds")
