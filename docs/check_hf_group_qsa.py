"""Check the three QSA paths against identical 32-slot cutoffs in the HF CLI."""

from check_hf_state_bits import RestoreSuite
from check_hf_state_bits import spec as previous
from hf_cli_suite import check

KERNEL = "ac8e0fd27fb6c3c8149e41de311f4a68dc0990b0"
BENCHMARK = "eaebd244a61afcd09b3baec7e6efa76f8fcfced43bf90a12e1904a5ab7a259a5"
CASES = {
    "early_parts": [4144, 65, 192],
    "early_group": [4144, 65, 192],
    "early_rust": [4144, 65, 192],
    "middle_parts": [12336, 321, 448],
    "middle_group": [12336, 321, 448],
    "middle_rust": [12336, 321, 448],
    "late_parts": [20528, 577, 704],
    "late_group": [20528, 577, 704],
    "late_rust": [20528, 577, 704],
    "deep_parts": [51248, 1537, 1664],
    "deep_group": [51248, 1537, 1664],
    "deep_rust": [51248, 1537, 1664],
    "edges_parts": [14338, 1, 2048],
    "edges_group": [14338, 1, 2048],
    "edges_rust": [14338, 1, 2048],
}
HASH = {
    "deep_group": "f3782862f8218d89a1afa7e92ba9e9355d67836479c92b3f72fc3169885c7aa9",
    "deep_parts": "f3782862f8218d89a1afa7e92ba9e9355d67836479c92b3f72fc3169885c7aa9",
    "deep_rust": "f3782862f8218d89a1afa7e92ba9e9355d67836479c92b3f72fc3169885c7aa9",
    "early_group": "e0a110b30763b8a89b45afb4669748481ee7dc417ced182c73450a15bbc07881",
    "early_parts": "e0a110b30763b8a89b45afb4669748481ee7dc417ced182c73450a15bbc07881",
    "early_rust": "e0a110b30763b8a89b45afb4669748481ee7dc417ced182c73450a15bbc07881",
    "edges_group": "8d1a0083a57f7d5e43811af287d0ef56abc56b8708b676f7c566edc8ff7c0d5b",
    "edges_parts": "8d1a0083a57f7d5e43811af287d0ef56abc56b8708b676f7c566edc8ff7c0d5b",
    "edges_rust": "8d1a0083a57f7d5e43811af287d0ef56abc56b8708b676f7c566edc8ff7c0d5b",
    "late_group": "59fdffe410c42d5d7130a9ca08f70ee3da6d73138f6642112e9f66bac4e07a09",
    "late_parts": "59fdffe410c42d5d7130a9ca08f70ee3da6d73138f6642112e9f66bac4e07a09",
    "late_rust": "59fdffe410c42d5d7130a9ca08f70ee3da6d73138f6642112e9f66bac4e07a09",
    "middle_group": "fbefadb902c7c9755e883614d4b79ae42ddf01fcc10b27c6013419477b99dcfd",
    "middle_parts": "fbefadb902c7c9755e883614d4b79ae42ddf01fcc10b27c6013419477b99dcfd",
    "middle_rust": "fbefadb902c7c9755e883614d4b79ae42ddf01fcc10b27c6013419477b99dcfd",
}


def spec():
    orig = previous()
    focus = "Qwen4GroupedQSA"
    modes = dict(orig.modes)
    params = dict(orig.params)
    hashes = {}
    for case, (tokens, small, big) in CASES.items():
        name = focus + "." + case
        path = case.rsplit("_", 1)[-1]
        modes[name] = "cuda_graph"
        digest = HASH[case]
        check(
            len(digest) == 64
            and int(digest, 16) > 0
            and hashes.setdefault(tokens, digest) == digest,
            "Different inputs for the same cutoffs",
        )
        params[name] = {
            "slots": 32,
            "capacity": 2048,
            "minimum": small,
            "maximum": big,
            "tokens": tokens,
            "rows": 8 if path == "parts" else 32,
            "rust": path == "rust",
            "output_words": 131072,
            "input_sha256": digest,
        }
    check(
        len(modes) == 69 and set(CASES) == set(HASH) and len(set(hashes.values())) == 5,
        "Incomplete QSA workloads",
    )
    return RestoreSuite(
        orig.package,
        focus,
        "group_qsa",
        orig.report.with_name("hf-group-qsa.json"),
        KERNEL,
        BENCHMARK,
        CASES,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
