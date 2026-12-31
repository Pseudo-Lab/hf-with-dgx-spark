"""Import only the four reviewed KREW packages, using the installed HF runner."""

import hashlib
import json
from pathlib import Path

from kernels._internals.cli import benchmark

ROOT = Path(__file__).resolve().parents[2] / "kernels"
PACKAGES = (
    "gb10-binary-draft",
    "gb10-qwen4-attention",
    "gb10-qwen4-lowbit",
    "gb10-rmsnorm-gated",
)


def workloads(package):
    result = {}
    scripts = {}
    seen = {}
    for path in benchmark.discover_benchmark_scripts(str(package), package):
        scripts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for cls in benchmark.discover_benchmark_classes(path, package):
            for method in dir(cls):
                if method.startswith("benchmark_") and callable(getattr(cls, method)):
                    case = method.removeprefix("benchmark_")
                    key = f"{cls.__name__}.{case}"
                    if key in seen:
                        raise ValueError(f"{key} in {seen[key]} and {path.name}")
                    seen[key] = path.name
                    result[key] = {
                        "script": path.name,
                        "has_reference": callable(getattr(cls, "verify_" + case, None)),
                    }
    if not result:
        raise ValueError(f"No workloads in {package}")
    return {"scripts": scripts, "workloads": result}


if __name__ == "__main__":
    print(
        json.dumps({p: workloads(ROOT / p) for p in PACKAGES}, sort_keys=True, indent=2)
    )
