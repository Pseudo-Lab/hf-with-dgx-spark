"""Check a scripts-first rollout with real workload classes and CPU substitutes."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import probe
import torch
from kernels._internals.cli import benchmark as runner

import kernels

compat = probe.compat
require = compat.check
RELEASE = "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4"


def one(mod, cls, key, task, wrong, hook):
    calls, history = [], []
    assemble = probe.assemble(key)

    def output(self):
        calls.append("assemble")
        return assemble(self)

    if hook:
        cls = type("WithOutput", (cls,), {"output_" + task: output})
    case = compat.observed(cls, task, False, history)
    with patch.object(
        kernels, "get_local_kernel", return_value=compat.operators(wrong)
    ):
        try:
            rows, _ = mod.run_benchmark_class(case, 2, 1, ".", True, "local")
            require(
                list(rows) == [task] and rows[task].verified is True,
                "Expected verification",
            )
            verdict = "pass"
        except RuntimeError as e:
            if str(e) == "Verification failed for " + task:
                verdict = "reject"
            elif str(e) == "Missing benchmark output for " + task:
                verdict = "missing"
            else:
                raise
    return [key, task, wrong, hook, len(calls), verdict]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--explicit", type=Path)
    a = p.parse_args()
    require(
        torch.version.cuda is None and not torch.cuda.is_available(), "Use a CPU wheel"
    )
    torch.use_deterministic_algorithms(True)
    source = probe.digest(runner.__file__)
    require(source == (probe.BASE if a.explicit else RELEASE), "Unexpected runner")
    engines = {"development" if a.explicit else "release": runner}
    if a.explicit:
        engines["explicit"] = probe.load(a.explicit, "explicit")
    results = {}
    for mode, mod in engines.items():
        rows = []
        for key, (sha, name, base) in compat.SPECS.items():
            script = compat.load(key, a.root / key / "benchmarks/benchmark.py", sha)
            cls = getattr(script, name)
            for task in (base, base.replace("base", "large")):
                for hook in (False, True):
                    for wrong in (False, True):
                        row = one(mod, cls, key, task, wrong, hook)
                        if mode == "explicit" and not hook:
                            verdict = "missing" if key == "rotary" else "reject"
                        else:
                            verdict = "reject" if wrong else "pass"
                        print(mode, *row, flush=True)
                        require(
                            row[-2] == int(hook and mode == "explicit")
                            and row[-1] == verdict,
                            "Changed behavior",
                        )
                        rows.append(row)
                    gc.collect()
        results[mode] = rows
    out = {
        "runner": source,
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "probe": probe.digest(probe.__file__),
        "compat": probe.digest(compat.__file__),
        "torch": str(torch.__version__),
        "results": results,
    }
    if a.explicit:
        out["explicit"] = probe.digest(a.explicit)
    with a.report.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
