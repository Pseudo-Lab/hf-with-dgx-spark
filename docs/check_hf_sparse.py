"""Check QSA bit controls, operand digests and paired HF CLI benchmarks offline."""

from check_hf_scan import workloads
from hf_cli_suite import ROOT, Suite, check

OUTPUT = ROOT / "reports/qwen4-gb10/gb10-01/hf-sparse.json"
KERNEL = "98e0698ac6a34c6ae87d826637a9ea2f69cfca6d"
BENCHMARK = "8c6083830fd2a69e435673dedfb4fe99af6b6b2066274383f987218d2c7ed13a"
WIDTHS = {"tiny": 2176, "random": 4096, "blocks": 8185}
SYMBOLS = {"plain": "attend", "prefetch": "attend_prefetch", "sparse": "attend_sparse"}
REFERENCE = {
    "blocks": [
        "c850e24adc065cddb732a145d694a201254a7dc8a4526135ba34951dafa6350b",
        "672370d39cfb6f66604fc52c226a9236caafbd1eaa2a0b3e92a446e92fcc30ed",
        0,
    ],
    "random": [
        "aea5c31b427aeb23681695927d4c4a67cf636b94eb858b397ef9b2b2dea68b1c",
        "c0481f30f36466e9187f59805f1b8f9c3380bb0951240249e9d3546846ba0792",
        0,
    ],
    "tiny": [
        "8df0edcfaf7be5be4b8490ae3041c00d75f124537e0784cdc3fe14600c93319f",
        "c72c432702e10535d9227f8b4d99afde6676c4f98e3f8487400b3f339dce1efe",
        132546,
    ],
}


class PrefillSuite(Suite):
    def header(self):
        return {**super().header(), "input_and_output_bits": self.params}


def spec():
    modes = workloads()
    params = {}
    lengths = {}
    check(
        set(REFERENCE) == set(WIDTHS) and REFERENCE["tiny"][2] == 132546,
        "Signed zero control",
    )
    for case, n in WIDTHS.items():
        digest, ref, neg = REFERENCE[case]
        for path, symbol in SYMBOLS.items():
            key = case + "_" + path
            name = "Qwen4SparsePrefill." + key
            lengths[key] = n
            modes[name] = "cuda_graph"
            params[name] = {
                "tokens": n,
                "symbol": symbol,
                "inputs_sha256": digest,
                "reference_sha256": ref,
                "last_tile_negative_zeros": neg,
            }
    check(len(modes) == 31, "Missing or duplicate workload")
    return PrefillSuite(
        "gb10-qwen4-attention",
        "Qwen4SparsePrefill",
        "tokens",
        OUTPUT,
        KERNEL,
        BENCHMARK,
        lengths,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
