"""Run only inside the disposable evaluation container, via humaneval_grade."""

import base64
import gzip
import hashlib
import importlib.metadata as md
import json
import os
import sys
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


def run():
    if not (
        sys.flags.isolated
        and sys.flags.optimize == 0
        and os.getuid() == 65534
        and Path("/.dockerenv").exists()
        and not os.access("/", os.W_OK)
        and set(os.listdir("/sys/class/net")) == {"lo"}
    ):
        raise RuntimeError("Use the offline container launcher")
    import evalplus.eval as oracle
    from evalplus.gen.util import trusted_exec
    from evalplus.sanitize import sanitize

    source = digest(Path(oracle.__file__).read_text().encode())
    if source != "905bef8d559bfd955780b670c93a76f5b7a4a09b2a521170ff67de15d389ff96":
        raise ValueError("Unexpected polynomial test handling")
    batch = json.load(sys.stdin)
    data = gzip.decompress(base64.b64decode(batch["test"], validate=True))
    if (
        digest(data)
        != "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"
    ):
        raise ValueError("Unexpected HumanEval+ release")
    problems = list(map(json.loads, data.splitlines()))
    trials = batch["solutions"]
    examples = []
    for p in problems:
        task = p["task_id"]
        gold = p["prompt"] + p["canonical_solution"]
        name = p["entry_point"]
        raw = trials[task]
        solution = sanitize(raw, entrypoint=name)
        status = []
        for split in ("base_input", "plus_input"):
            tests = p[split]
            outputs, ref = trusted_exec(gold, tests, name, record_time=True)

            def verdict(
                program,
                tests=tests,
                outputs=outputs,
                ref=ref,
                name=name,
                atol=p["atol"],
            ):
                return oracle.untrusted_check(
                    "humaneval",
                    program,
                    tests,
                    name,
                    expected=outputs,
                    atol=atol,
                    ref_time=ref,
                    fast_check=True,
                )[0]

            if batch["control"] and (verdict(gold) != "pass" or verdict("") != "fail"):
                raise ValueError("Positive or empty solution control failed on " + task)
            status.append(verdict(solution))
        examples.append(
            {
                "task": task,
                "raw": digest(raw.encode()),
                "solution": digest(solution.encode()),
                "empty": not bool(solution.strip()),
                "tests": [len(p[k]) for k in ("base_input", "plus_input")],
                "status": status,
            }
        )
    packages = ["evalplus", "numpy", "psutil", "tree-sitter", "tree-sitter-python"]
    print(
        json.dumps(
            {
                "judge": source,
                "python": sys.version.split()[0],
                "versions": {k: md.version(k) for k in packages},
                "examples": examples,
                "control": batch["control"],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    run()
