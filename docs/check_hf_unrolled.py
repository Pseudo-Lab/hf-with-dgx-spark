"""Validate 119 workloads and unrolled W3/P4 projections on three HF CLI builds."""

from check_hf_mixed import spec as mixed
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-unrolled.json"
KERNEL = "eb778c666bc58f2788cd959addbc1e8b7906ae14"
BENCHMARK = "5faf5e35cf9dc5b68ac66cf1f9a85d21015ad7e1747216b76f1e404a959cf3ef"


def spec():
    prior = mixed()
    modes = prior.modes.copy()
    params = prior.params.copy()
    cases = {
        "up_one": ["up", 1, 1, 8],
        "up_three": ["up", 3, 1, 24],
        "up_four": ["up", 4, 2, 32],
        "up_seven": ["up", 7, 1, 56],
        "up_eight": ["up", 8, 1, 64],
        "up_shared": ["up", 8, 8, 64],
        "down_one": ["down", 1, 1, 8],
        "down_three": ["down", 3, 1, 24],
        "down_four": ["down", 4, 2, 32],
        "down_seven": ["down", 7, 1, 56],
        "down_eight": ["down", 8, 1, 64],
        "down_shared": ["down", 8, 8, 64],
    }
    for name, (part, width, sharing, slots) in cases.items():
        key = "UnrolledMixed." + name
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
        "UnrolledMixed",
        "unrolled",
        REPORT,
        KERNEL,
        BENCHMARK,
        cases,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
