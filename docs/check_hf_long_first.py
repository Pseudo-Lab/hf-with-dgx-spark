"""Check the long-first schedule with the previous KV contents and 32-slot inputs."""

from check_hf_short_delta import spec as previous
from check_hf_state_bits import RestoreSuite
from hf_cli_suite import check

KERNEL = "4cce720661bd7358ec00d83acc72c1040550a2dc"
BENCHMARK = "64e5e7ee56424fa09c08236376072db09e341c00f17d3d2b2f796055da47a6fd"
CASES = {
    "early_long": [128, 512],
    "middle_long": [384, 512],
    "late_long": [640, 512],
    "deep_long": [1600, 512],
    "edges_long": [0, 512],
    "edges_adjacent": [0, 2048],
}
HASH = {
    "deep_long": "f3782862f8218d89a1afa7e92ba9e9355d67836479c92b3f72fc3169885c7aa9",
    "early_long": "e0a110b30763b8a89b45afb4669748481ee7dc417ced182c73450a15bbc07881",
    "edges_adjacent": "8d1a0083a57f7d5e43811af287d0ef56abc56b8708b676f7c566edc8ff7c0d5b",
    "edges_long": "8d1a0083a57f7d5e43811af287d0ef56abc56b8708b676f7c566edc8ff7c0d5b",
    "late_long": "59fdffe410c42d5d7130a9ca08f70ee3da6d73138f6642112e9f66bac4e07a09",
    "middle_long": "fbefadb902c7c9755e883614d4b79ae42ddf01fcc10b27c6013419477b99dcfd",
}


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    focus = "Qwen4GroupedQSA"
    for case, (_, cutoff) in CASES.items():
        key = focus + "." + case
        base = params[focus + "." + case.split("_")[0] + "_rust"]
        check(
            base["input_sha256"] == HASH[case] and base["rust"] is True,
            "Different input for grouped QSA",
        )
        modes[key] = "cuda_graph"
        params[key] = dict(base, cutoff=cutoff)
    check(
        len(modes) == 79 and set(HASH) == set(CASES) and len(set(HASH.values())) == 5,
        "Incomplete QSA schedule comparison",
    )
    return RestoreSuite(
        original.package,
        focus,
        "long_first",
        original.report.with_name("hf-long-first.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
