"""Check the compatibility matrix without downloading or importing any benchmarks."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

PUBLISHED = ("rotary", "aiter-rope", "triton-kernels", "gpt-oss-triton-kernels")
CONTROLS = ("separate", "shared", "overlap", "rebind", "view", "new_view")
VERSIONS = ("original", "snapshot", "guard")


def expected():
    for version in VERSIONS:
        for case in (*PUBLISHED, *CONTROLS):
            for wrong in (False, True):
                missing = case == "rotary"
                info = ["none" if missing else "tensor"]
                outcome = "reject" if wrong else "pass"
                if version == "original" and case in CONTROLS[1:]:
                    outcome = "pass"
                if version == "snapshot" and case in PUBLISHED:
                    outcome = "missing" if missing else "reject"
                if outcome != "missing":
                    shared = version != "guard" and case in ("shared", "rebind")
                    info.append("same" if shared else "independent")
                yield [version, case, wrong, info, outcome]


def check(doc):
    if (
        doc["script"] != hashlib.sha256((HERE / "compat.py").read_bytes()).hexdigest()
        or doc["torch"] != "2.14.1+cpu"
    ):
        raise ValueError("Unexpected collector or PyTorch build")
    if json.dumps(doc["rows"]) != json.dumps(list(expected())):
        raise ValueError("Unexpected results or missing controls")


if __name__ == "__main__":
    data = json.loads((HERE / "controls.json").read_bytes())
    check(data)
    print("Verified", len(data["rows"]), "CPU cases")
