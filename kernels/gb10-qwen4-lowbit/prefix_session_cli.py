"""Run five serial requests against archived original outputs, including a repeat."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import long_answers_check as audit
from long_answers_check import ev, text

ORDER = ("16384-table", "16384-explain", "16384-table", "8192-table", "4096-table")


def verify(controls, rows):
    checked = []
    stored = None
    for i, (key, row) in enumerate(zip(ORDER, rows, strict=True)):
        reference = audit.outputs(controls, key)
        cap, task = audit.CASES[key]
        n = text.LENGTH[cap]
        ids = row["generated_ids"]
        length = reference["tokens"]
        digest = hashlib.sha256(json.dumps(ids[:length]).encode()).hexdigest()
        # The CLI applies the same limit to all prompts. Only compare the
        # archived prefix of the explanation (the old run used a 256-token cap).
        ev.check(
            row["profile"] == "lossless-plus"
            and row["capacity"] == audit.CAP
            and row["prompt_tokens"] == n
            and len(ids) >= length
            and (len(ids) == length or (task == "explain" and not reference["eos"]))
            and digest == reference["output"],
            f"Changed output at request {i + 1}",
        )
        hit = row["prefix_reuse"]
        if stored is None:
            stored = hit["stored_bytes"]
        ev.check(
            hit["request"] == i + 1
            and hit["stored_bytes"] == stored
            and set(stored) == {"qsa", "delta", "experts"}
            and all(v > 0 for v in stored.values())
            and stored["delta"] <= 6 << 30,
            "Unexpected cache owner or byte count",
        )
        if i == 0:
            ev.check(
                hit["delta_actions"] == {"save": 30}
                and not (hit["expert_rows"] or hit["qsa_rows"] or hit["delta_rows"]),
                "Anchor cache was not empty",
            )
        if i == 2:
            ev.check(
                hit["expert_rows"] == n * 40
                and hit["qsa_rows"] == n * 10
                and hit["delta_rows"] == (n - 320) // 64 * 64 * 30
                and hit["delta_actions"] == {"hit": 30},
                "Identical prompt missed its anchors",
            )
        if i >= 3:
            ev.check(
                hit["expert_bypassed"]
                and hit["qsa_rows"] == hit["delta_rows"] == hit["expert_rows"] == 0,
                "Reused a shorter, differently padded prompt",
            )
        checked.append(
            {"key": key, "verified_ids": length, "output": digest, "reuse": hit}
        )
    return checked


def check_budget(rows, gib):
    snapshot = None
    last_peak = 0
    for row in rows:
        info = dict(row["cuda_budget"])
        reserved = info.pop("peak_reserved_bytes")
        peak = info.pop("peak_allocated_bytes")
        if snapshot is None:
            snapshot = info
        left = info["available_bytes"]
        if info["cgroup_remaining_bytes"] is not None:
            left = min(left, info["cgroup_remaining_bytes"])
        ev.check(
            info == snapshot
            and info["reserve_bytes"] == gib << 30
            and 0 < peak <= reserved <= info["limit_bytes"]
            and last_peak <= reserved
            and info["limit_bytes"]
            <= info["previous_limit_bytes"]
            <= info["device_bytes"]
            and info["limit_bytes"] + (gib << 30) <= left,
            "Unverified memory ceiling or peak",
        )
        last_peak = reserved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--reserve-gib", type=int, help="Also check the native allocator limit"
    )
    p.add_argument(
        "--mapped",
        action="store_true",
        help="Exercise mapped loading and sparse QSA updates",
    )
    p.add_argument("--mapped-grams", action="store_true")
    a = p.parse_args()
    a.records, a.ranked = ev.OUT, audit.old.OUT
    _, controls = audit.control(a)
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("generate.py")),
        str(a.root),
        "--rust-32k",
        "--reuse-prefix",
        *(["--reserve-gib", str(a.reserve_gib)] if a.reserve_gib is not None else []),
        *(["--mapped-pack", "--mapped-grams", "--sparse-tail"] if a.mapped else []),
        *(["--mapped-grams"] if a.mapped_grams and not a.mapped else []),
        "--max-new-tokens",
        "512",
        "--jsonl",
        *(text.prompt(*audit.CASES[key]) for key in ORDER),
    ]
    raw = subprocess.check_output(command, encoding="utf-8")
    rows = [json.loads(line) for line in raw.splitlines()]
    if a.reserve_gib is not None:
        check_budget(rows, a.reserve_gib)
    for record, row in zip(verify(controls, rows), rows, strict=True):
        if a.mapped_grams and not a.mapped:
            ev.check(row["mapped_grams"] is True, "Missing mapped n-grams")
            record["mapped_grams"] = True
            record["dispatch"] = row["prefill_dispatch"]
        if a.mapped:
            ev.check(
                all(
                    row.get(k) is True
                    for k in (
                        "rust_pack",
                        "mapped_pack",
                        "mapped_grams",
                        "sparse_tail_requested",
                    )
                ),
                "Missing mapped or sparse path",
            )
            record["dispatch"] = row["prefill_dispatch"]
        if a.reserve_gib is not None:
            record["cuda_budget"] = row["cuda_budget"]
        print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
