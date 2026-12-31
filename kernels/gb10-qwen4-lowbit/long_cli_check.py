"""Check the four 32K CLI digests and dispatch counts without model weights."""

import argparse
import re

import long_answers_check as audit
import summarize
from long_answers_check import ev, text


def validate(record, controls, git):
    rev = record["revision"]
    ev.check(
        re.fullmatch("[0-9a-f]{40}", rev)
        and record["model"] == ev.REVISION
        and record["options"] == ["--rust-32k", "--max-new-tokens", "512", "--jsonl"],
        "Wrong checkpoint or CLI",
    )
    sources = record["sources"]
    ev.check(
        set(sources) == {"generate.py", "long_answers_cli.py", "long_answers_check.py"},
        "Missing CLI script",
    )
    for k, digest in sources.items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(rev, ev.HERE / k) == digest,
                "Changed CLI source",
            )
    for cap, row in zip(text.LENGTH, record["tables"], strict=True):
        name = f"{cap}-table"
        ref = audit.outputs(controls, name)
        ev.check(
            row
            == {
                "positions": text.LENGTH[cap],
                "ids": ref["tokens"],
                "sha256": ref["output"],
                "calls": audit.expected(name, "B"),
            },
            "Changed CLI digest, length or calls",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    audit.args(p)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    _, controls = audit.control(a)
    record = ev.read(a.folder / "cli.json")
    validate(record, controls, a.git)
    print("Verified original IDs", sum(row["ids"] for row in record["tables"]))
