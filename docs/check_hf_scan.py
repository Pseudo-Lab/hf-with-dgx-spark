"""Recalculate QSA and DeltaNet timings across three local builds of the HF CLI."""

from hf_cli_suite import ROOT, Suite

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-delta-scan.json"
KERNEL = "cef77da60dee70fa5708bbd579540fc1974b6543"
BENCHMARK = "2d135fbe7626533a09b5f36e01c65ea7409d5b81dc21fc9a4601e902fc5a13d0"
LENGTHS = {"short": 256, "partial": 1025, "long": 8192}


def workloads():
    return {
        "Qwen4DecodeAttention.short": "eager",
        "Qwen4DecodeAttention.long": "eager",
        "Qwen4GroupSelection.prompt": "eager",
        **{"Qwen4DeltaScan." + tag: "cuda_graph" for tag in LENGTHS},
        **{
            f"Qwen4RankedAttention.{kind}{n}": "cuda_graph"
            for kind in ("joint", "rust", "split", "striped")
            for n in (4, 8, 16, 32)
        },
    }


suite = Suite(
    "gb10-qwen4-attention",
    "Qwen4DeltaScan",
    "scan_tokens",
    REPORT,
    KERNEL,
    BENCHMARK,
    LENGTHS,
    workloads(),
    {},
)
if __name__ == "__main__":
    suite.main(__doc__)
