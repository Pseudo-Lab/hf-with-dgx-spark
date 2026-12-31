"""Compare new Qwen4 CLI processes over one real three-request development session."""

import json
import math
import re
from decimal import Decimal
from pathlib import Path

import edit_plan as edit
import pick_plan as pick
import tasks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECK = edit.check
ENGINE = pick.ENGINE
PROFILES = ("bf16", "w3")
CAPS = (1024, 512, 128, 128, 512, 1024)
STUDY = ("launch-plan.md", "launch_plan.py", "run_launch.py", "test_launch.py")
# GNU time's elapsed seconds, user and system CPU seconds, peak RSS in KiB
# and exit code. No argument strings or local paths.
FORMAT = "%e %U %S %M %x"


def flags(profile, cap):
    CHECK(profile in PROFILES and cap in CAPS and type(cap) is int, "Unknown decoder")
    if cap == 1024:
        return [*edit.FLAGS[profile], "--rust-choice"]
    # Derive the short recipe from spark_profile.wide, keeping the same
    # operations and preflight. Only change the verification capacity.
    return [
        "--spark",
        profile,
        "--cycle-width",
        str(cap),
        "--qsa-fixed",
        "8",
        "--linked-rows",
        "fused",
        "--linked-shared",
        "--linked-ple",
        "--device-preflight",
        "--linked-commit",
        "--compact-draft-graphs",
        "--count-hint",
        *(
            ["--graph-grams", "recent", "--ahead-grams"]
            if profile == "bf16"
            else ["--narrow-int8", "--w3-narrow"]
        ),
        "--code-lookup",
        "--rust-choice",
    ]


def command(profile, cap, root, cached, prompts, limit=tasks.LIMIT):
    CHECK((cached is None) == (profile == "bf16"), "Wrong source of weights")
    CHECK(root.name == tasks.REV, "Wrong model revision")
    CHECK(prompts and type(limit) is int and 0 < limit <= tasks.LIMIT, "Invalid task")
    for ids in prompts:
        CHECK(
            ids
            and len(ids) + limit <= 32768
            and all(type(i) is int and 0 <= i < 248320 for i in ids),
            "Invalid token stream",
        )
    return [
        "generate.py",
        str(root),
        *flags(profile, cap),
        *(["--cached", str(cached)] if cached else []),
        "--prompt-ids",
        "--jsonl",
        "--max-new-tokens",
        str(limit),
        *[",".join(map(str, ids)) for ids in prompts],
    ]


def fixtures(profile, source, updates):
    examples, weights = edit.fixtures(profile, source, updates)
    chosen = examples[:3]
    CHECK(
        [r["case"] for r in chosen] == ["bench"] * 3
        and [r["kind"] for r in chosen] == list(edit.CATEGORIES[:3]),
        "Wrong product or stage order",
    )
    for turn, r in enumerate(chosen, 1):
        r["text"] = (
            source / profile / "bench" / f"r{turn}" / "response.txt"
        ).read_text()
    return chosen, weights


def manifest(profile, cap, chosen, weights):
    return {
        "engine": ENGINE,
        "revision": tasks.REV,
        "profile": profile,
        "cache_sha256": weights,
        "limit": tasks.LIMIT,
        "flags": flags(profile, cap),
        "cap": cap,
        "inputs": [edit.dimensions(t) for t in chosen],
    }


def verify_line(rec, example, profile, cap):
    CHECK(
        rec["prompt_tokens"] == len(example["prompt"])
        and rec["generated_ids"] == example["ids"]
        and tasks.digest(json.dumps(rec["generated_ids"]).encode())
        == example["gold"]["output"]
        and rec["text"] == example["text"]
        and rec["eos"] == (example["ids"][-1] in (248044, 248046)),
        "The CLI output differs from the original delivery",
    )
    CHECK(
        rec["engine"] == "stream"
        and rec["profile"] == ("lossless-plus" if profile == "bf16" else "user-cache")
        and rec["screen_head"] is False
        and rec["screen_bits"] is None
        and rec["prompt_ids"] is True
        and not rec["thinking"]
        and rec["rust_choice"] is rec["code_lookup"] is True
        and rec["proposal_depth"] == 7
        and rec["device_preflight"] is True
        and rec["linked_shared"] is True
        and rec["choice_calls"] == rec["verification_blocks"] > 0
        and rec["choice_bytes"] > 0
        and rec.get("cycle_width", 128) == cap
        and ("cycle_width" in rec) == (cap >= 256),
        "Unexpected CLI mode, truncated target or missing Rust selection",
    )
    for n in (256, 512, 1024):
        key = f"cycles{n}"
        if n <= cap:
            CHECK(type(rec[key]) is int and rec[key] >= 0, "Missing width counter")
        else:
            CHECK(key not in rec, "Unexpected wide graph")
    CHECK(
        0 < rec["ttft_seconds"] < rec["total_seconds"]
        and math.isfinite(rec["total_seconds"]),
        "Bad CLI clock",
    )


def verify_trace(rec, history, cap):
    counts = [r[1] for r in history]
    CHECK(
        rec["choice_calls"] == rec["verification_blocks"] == len(history)
        and all(0 < n < cap for n in counts)
        and rec["proposals"] == sum(r[0] for r in history)
        and rec["matches"] == sum(r[2] for r in history)
        and rec["verified_proposals"] == sum(counts)
        and rec["copied_proposals"] == sum(r[3] for r in history)
        and rec["prompt_blocks"] == sum(r[4] is not None for r in history)
        and rec["prompt_proposals"] == sum(r[1] for r in history if r[4] is not None)
        and rec["prompt_matches"] == sum(r[2] for r in history if r[4] is not None)
        and rec["octet_blocks"] == counts.count(127)
        and all(
            rec.get(f"cycles{n}", 0) == counts.count(n - 1) for n in (256, 512, 1024)
        ),
        "Timed CLI counters differ from independent verification",
    )


def gnu_ns(raw):
    CHECK(
        isinstance(raw, str)
        and re.fullmatch(
            r"[0-9]+\.[0-9]{2} [0-9]+\.[0-9]{2} [0-9]+\.[0-9]{2} [1-9][0-9]* 0\n", raw
        ),
        "GNU time must report one successful process",
    )
    return int(Decimal(raw.split()[0]) * 1_000_000_000)


def elapsed(stamps):
    CHECK(
        len(stamps) == 5
        and all(
            len(m) == 3 and all(type(w) is int and w > 0 for w in m) for m in stamps
        ),
        "Expected launch, three complete lines and process exit",
    )
    spans = [[w - v for v, w in zip(stamps[0], m, strict=True)] for m in stamps[1:]]
    for n, row in enumerate(spans):
        CHECK(
            all(t > 0 for t in row)
            and (not n or all(y > x for x, y in zip(spans[n - 1], row, strict=True)))
            and max(row) - min(row) < max(50_000_000, row[0] // 1000),
            "Clock discontinuity or missing boundary",
        )
    return spans


def verify_times(stamps, gnu, rows):
    CHECK(len(rows) == 3, "Incomplete CLI output")
    spans = elapsed(stamps)
    outer = spans[-1][0]
    CHECK(abs(outer - gnu_ns(gnu)) < 100_000_000, "GNU time and observer disagree")
    due = 0
    for i, r in enumerate(rows):
        due += round(r["total_seconds"] * 1e9)
        CHECK(0 < due < spans[i][0], "CLI reports longer than its elapsed lifetime")
    return spans
