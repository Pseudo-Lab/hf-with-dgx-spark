"""Verify all 24 binary draft benchmarks, including DFlux W4/W8 outputs."""

from check_hf_draft import workloads
from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-dflux.json"
KERNEL = "1a5afa893c79f43a874ecc6fb09a2cd7d5e08ff4"
BENCHMARK = "dfb4e9879f18bc71cb507dcde5522cc87676cef97b69e4ffb2f062bb4850f0cd"


def spec():
    params = workloads()
    shapes = {}
    for bits in (4, 8):
        name = f"w{bits}"
        shapes[name] = [bits, 8, 4096, 2048]
        params["DFluxOutput." + name] = {
            "bits": bits,
            "positions": 8,
            "k": 4096,
            "n": 2048,
        }
    modes = {
        key: "eager" if value is None else "cuda_graph" for key, value in params.items()
    }
    return Suite(
        "gb10-binary-draft",
        "DFluxOutput",
        "projections",
        REPORT,
        KERNEL,
        BENCHMARK,
        shapes,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
