"""Recheck the 133 low-bit CLI workloads and all six W4 screening configurations."""

from check_hf_panel_fit import spec as previous
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-affine.json"
KERNEL = "a6c952c52f2956b4d0d698e045dd9e451d1124f2"
BENCHMARK = "388ad4a4600a389a68dffe2eb76e4de0cf7abd55a67d43d49921ad17c80b7ae1"


def spec():
    old = previous()
    modes, params = old.modes.copy(), old.params.copy()
    cases = {}
    for label in ("grouped", "native"):
        for width in (2, 4, 8):
            name = f"{label}{width}"
            key = "AffineMaximum." + name
            cases[name] = [label, width]
            modes[key] = "cuda_graph"
            params[key] = {
                "positions": width,
                "group": 32,
                "native": label == "native",
                "vocab": 248320,
            }
    return Suite(
        "gb10-qwen4-lowbit",
        "AffineMaximum",
        "heads",
        REPORT,
        KERNEL,
        BENCHMARK,
        cases,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
