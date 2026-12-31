"""Recheck the 139 low-bit CLI workloads and six progressive expert projections."""

from check_hf_affine import spec as previous
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-prefix.json"
KERNEL = "a6e7de40ac6b4bc856d11d63725cc9627b3bc970"
BENCHMARK = "39945460f4fe70b9d4eea15c4320d6cdf19bf9830adfe4374251f6516cec344d"


def spec():
    old = previous()
    modes, params = old.modes.copy(), old.params.copy()
    cases = {}
    for label in ("up", "down"):
        for width in (2, 3, 4):
            name = f"{label}{width}"
            key = "NestedExperts." + name
            cases[name] = [label, width]
            modes[key] = "cuda_graph"
            params[key] = {
                "positions": 4,
                "up": label == "up",
                "experts": 32,
                "bits": width,
            }
    return Suite(
        "gb10-qwen4-lowbit",
        "NestedExperts",
        "projections",
        REPORT,
        KERNEL,
        BENCHMARK,
        cases,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
