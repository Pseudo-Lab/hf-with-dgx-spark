"""Verify all 181 workloads and three pairs of 128-row HF projections."""

from check_hf_signed_panel import SignedSuite
from check_hf_w3_loads import spec as previous
from hf_cli_suite import check

KERNEL = "cfd4a9de0777e93c0cdd2e402908374e4b5def9a"
BENCHMARK = "730e3ef533474055dba0d271340541e6350cc0d597a1a43672d184682498ebd3"
HASH = {
    "joint": "cf2d4541974f6eaf577f315117a0ab78d523bd65328d6389d13015d818b68b37",
    "output": "4216f893fbdae3cbe02e3157efc0a83509c8f8431b4e85132d32ac70c591e410",
    "query": "6a545db1d8cc39a3ff5e16cc767b5d139ec0f9d80767d6dd87233218c24af4a8",
}
CASES = {
    kind + "128_" + name: [kind, name == "interleaved"]
    for kind in ("joint", "query", "output")
    for name in ("panels", "interleaved")
}


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    check(
        set(HASH) == {kind for kind, _ in CASES.values()}
        and len(set(HASH.values())) == 3,
        "Missing packed fixtures",
    )
    for label, (kind, interleaved) in CASES.items():
        name = "SignedAttention." + label
        shape = original.params["SignedAttention." + kind + "32_mixed"]
        modes[name] = "cuda_graph"
        params[name] = {
            **shape,
            "rows": 128,
            "interleaved": interleaved,
            "input_sha256": HASH[kind],
        }
    check(len(modes) == 181, "Expected complete HF package")
    return SignedSuite(
        original.package,
        "SignedAttention",
        "wide",
        original.report.with_name("hf-interleaved.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
