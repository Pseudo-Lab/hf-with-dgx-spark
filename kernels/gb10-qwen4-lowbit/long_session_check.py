"""Verify the five CLI requests from archived digests without loading Qwen."""

import argparse
import re

import long_answers_check as audit
import prefix_session_cli as cli
import summarize
from long_answers_check import ev, text


def validate(record, controls, git, *, reserved=False):
    rev = record["revision"]
    ev.check(
        re.fullmatch("[0-9a-f]{40}", rev)
        and record["model"] == ev.REVISION
        and record["options"]
        == [
            "--rust-32k",
            "--reuse-prefix",
            *(
                [
                    "--reserve-gib",
                    "24",
                    "--mapped-pack",
                    "--mapped-grams",
                    "--sparse-tail",
                ]
                if reserved
                else ["--mapped-grams"]
            ),
            "--max-new-tokens",
            "512",
            "--jsonl",
        ],
        "Wrong checkpoint or flags",
    )
    sources = record["sources"]
    files = {"generate.py", "prefix_session.py"}
    if reserved:
        files.update(("prefix_session_cli.py", "gb10_memory.py"))
        cli.check_budget(record["requests"], 24)
        first = record["requests"][0]["cuda_budget"]
        available = first["available_bytes"]
        if first["cgroup_remaining_bytes"] is not None:
            available = min(available, first["cgroup_remaining_bytes"])
        limit = min(first["previous_limit_bytes"], (available - (24 << 30)) >> 20 << 20)
        ev.check(limit - 1 <= first["limit_bytes"] <= limit, "Wrong budget rounding")
    ev.check(set(sources) == files, "Missing source")
    for name, digest in sources.items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(rev, ev.HERE / name) == digest,
                "Changed session source",
            )
    anchor = text.LENGTH[16384]
    p = (anchor - 320) // 64 * 64
    retained = {"experts": 2706382360, "qsa": 1555174400, "delta": 4516811800}
    # First save, a different task, a full repeat and two shorter prompts.
    actions = [
        {"save": 30},
        {"hit": 1, "changed": 29},
        {"hit": 30},
        {"short": 30},
        {"short": 30},
    ]
    for i, (key, row) in enumerate(zip(cli.ORDER, record["requests"], strict=True)):
        ref = audit.outputs(controls, key)
        ev.check(
            row["key"] == key
            and row["verified_ids"] == ref["tokens"]
            and row["output"] == ref["output"]
            and (reserved or row["mapped_grams"] is True),
            "Wrong CLI output or n-gram mapping",
        )
        hit = row["reuse"]
        ev.check(
            hit["request"] == i + 1
            and hit["stored_bytes"] == retained
            and hit["delta_actions"] == actions[i]
            and hit["delta_rows"] == actions[i].get("hit", 0) * p
            and hit["expert_bypassed"] is (i not in (0, 2))
            and hit["qsa_rows"] == (anchor * 10 if i == 2 else 0)
            and hit["expert_rows"] == (anchor * 40 if i == 2 else 0),
            "Wrong layers, bytes, repeat or bypass",
        )
        calls = audit.expected(key, "B")
        if i == 0:
            calls["scan"] = {"delta_scan": 60}
            calls["fusion"] = {"fused_delta_prepare": 60}
        if i == 2:
            calls["qsa"] = {}
        ev.check(row["dispatch"] == calls, "Changed prefill calls")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    audit.args(p)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    _, controls = audit.control(a)
    for name in ("session", "reserved"):
        record = ev.read(a.folder / f"{name}.json")
        validate(record, controls, a.git, reserved=name == "reserved")
        print(name, "compared IDs", sum(r["verified_ids"] for r in record["requests"]))
