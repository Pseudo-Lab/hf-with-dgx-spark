"""Collect a full boundary test and four sanitizer reports without machine paths."""

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = ("memcheck", "initcheck", "synccheck", "racecheck")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(path):
    text = path.read_text()
    (line,) = [
        s.removeprefix("passed ") for s in text.splitlines() if s.startswith("passed ")
    ]
    return json.loads(line), text


def evidence(logs, cache):
    full, _ = parse(logs / "all.log")
    quick, _ = parse(logs / "once.log")
    checks = {}
    for tool in TOOLS:
        replay, text = parse(logs / (tool + ".log"))
        (message,) = [k.strip("= ") for k in text.splitlines() if "SUMMARY:" in k]
        if replay != quick or re.search(
            "no kernels were|no attachable process", text, flags=re.IGNORECASE
        ):
            raise ValueError(f"Invalid {tool} replay")
        expected = (
            "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
            if tool == "racecheck"
            else "ERROR SUMMARY: 0 errors"
        )
        if message != expected:
            raise ValueError(f"{tool} failed: {message}")
        checks[tool] = {"result": replay, "summary": message}
    return {
        "full": full,
        "quick": quick,
        "sources": {
            k: sha(HERE / k)
            for k in ("bounds.py", "grouped.py", "device.rs", "device.ptx")
        },
        "codec": sha(HERE.parent / "mx-expert" / "codec.py"),
        "bank": json.loads((cache / "layer-00.json").read_text())["sha256"],
        "sanitizers": checks,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("logs", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    a = cli.parse_args()
    data = evidence(a.logs, a.cache)
    with a.output.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
