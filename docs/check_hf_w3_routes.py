"""Validate 95 low-bit workloads and W3 route boundaries on three HF CLI builds."""

from check_hf_residual import spec as residual
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-w3-routes.json"
KERNEL = "a929e19396f148e495cc355f62b85f1568c37e4b"
BENCHMARK = "d6f3f5061fdaf22c195e22f71391d894bb371f0986288e99d2fb829a4503b905"


def spec():
    prior = residual()
    modes = prior.modes.copy()
    params = prior.params.copy()
    cases = {
        "eight_unique": ["up", 8, 1],
        "eight_shared": ["up", 8, 8],
        "up_1": ["up", 32, 1],
        "up_3": ["up", 32, 3],
        "up_4": ["up", 32, 4],
        "up_5": ["up", 32, 5],
        "up_32": ["up", 32, 32],
        "down_1": ["down", 32, 1],
        "down_3": ["down", 32, 3],
        "down_4": ["down", 32, 4],
        "down_5": ["down", 32, 5],
        "down_32": ["down", 32, 32],
    }
    for name, (part, width, sharing) in cases.items():
        key = "W3Routes." + name
        modes[key] = "cuda_graph"
        params[key] = {
            "requests": width,
            "part": part,
            "sharing": sharing,
            "experts": 256,
        }
    return Suite(
        "gb10-qwen4-lowbit",
        "W3Routes",
        "routes",
        REPORT,
        KERNEL,
        BENCHMARK,
        cases,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
