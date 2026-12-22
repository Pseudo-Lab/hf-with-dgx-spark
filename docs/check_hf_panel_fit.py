"""Verify 127 low-bit HF workloads, including W2/W3 expert scale selection."""

from check_hf_unrolled import spec as previous
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-panel-fit.json"
KERNEL = "118f835186cee657db43b6118bd3e158972cfa05"
BENCHMARK = "8e9d527d2e7622d2fb47daa7e8e995fa14607bf5066621ce700ab7bcffa81347"


def spec():
    old = previous()
    modes = old.modes.copy()
    params = old.params.copy()
    cases = {}
    for mode in ("fit", "rank"):
        for bits in (2, 3):
            for cycle in (False, True):
                name = f"{mode}_w{bits}_" + ("cyclic" if cycle else "open")
                cases[name] = [mode, bits, cycle, 8192]
                key = "ExpertScale." + name
                modes[key] = "cuda_graph"
                params[key] = {
                    "bits": bits,
                    "operation": mode,
                    "cyclic": cycle,
                    "panels": 8192,
                }
    return Suite(
        "gb10-qwen4-lowbit",
        "ExpertScale",
        "scales",
        REPORT,
        KERNEL,
        BENCHMARK,
        cases,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
