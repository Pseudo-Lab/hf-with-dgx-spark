"""Validate 107 low-bit workloads and mixed W3/P4 experts on three HF CLI builds."""

from check_hf_w3_routes import spec as w3_routes
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-mixed.json"
KERNEL = "c4034433b5065ceea64e4cb54702f40a6e501933"
BENCHMARK = "03aa41668957b241bda90a73d6934e3956b349b9ed2e18f3071ec67b028cb9c4"


def spec():
    prior = w3_routes()
    modes = prior.modes.copy()
    params = prior.params.copy()
    cases = {
        "up_direct": ["up", 1, 1, 8],
        "up_eight": ["up", 8, 1, 64],
        "up_unique": ["up", 32, 1, 256],
        "up_shared": ["up", 32, 4, 256],
        "up_wide": ["up", 128, 8, 1024],
        "up_grouped": ["up", 0, 0, 214],
        "down_direct": ["down", 1, 1, 8],
        "down_eight": ["down", 8, 1, 64],
        "down_unique": ["down", 32, 1, 256],
        "down_shared": ["down", 32, 4, 256],
        "down_wide": ["down", 128, 8, 1024],
        "down_grouped": ["down", 0, 0, 214],
    }
    for name, (part, width, sharing, slots) in cases.items():
        key = "MixedExperts." + name
        modes[key] = "cuda_graph"
        params[key] = {
            "requests": width,
            "part": part,
            "sharing": sharing,
            "experts": 256,
            "w3": 128,
            "slots": slots,
        }
    return Suite(
        "gb10-qwen4-lowbit",
        "MixedExperts",
        "mixed",
        REPORT,
        KERNEL,
        BENCHMARK,
        cases,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
