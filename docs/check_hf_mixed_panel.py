"""Verify eager and captured FMA panels with the same six fixed inputs."""

from check_hf_signed_panel import HASH, SignedSuite
from check_hf_signed_panel import spec as previous
from hf_cli_suite import check

KERNEL = "41b57b8decfea102c077b8e5d1ca6b2b464a6e9e"
BENCHMARK = "2e8b67e973af8f43843dfb7b36fc41d2672e713d36d01d57e22ae2bab8e942e7"
CASES = {
    f"{kind}{n}" + suffix: [kind, n, suffix != "", suffix == "_mixed"]
    for kind in ("joint", "query", "output")
    for n in (29, 32)
    for suffix in ("", "_paired", "_mixed")
}


def spec():
    original = previous()
    params = dict(original.params)
    modes = dict(original.modes)
    for label, (kind, n, paired, mixed) in CASES.items():
        name = "SignedAttention." + label
        old = "SignedAttention." + kind + str(n)
        modes[name] = "cuda_graph"
        params[name] = {**original.params[old], "paired": paired, "mixed": mixed}
        check(params[name]["input_sha256"] == HASH[kind + str(n)], "Changed fixture")
    check(len(modes) == 157 and len(CASES) == 18, "Incomplete signed panel coverage")
    return SignedSuite(
        original.package,
        "SignedAttention",
        "panels",
        original.report.with_name("hf-mixed-panel.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
