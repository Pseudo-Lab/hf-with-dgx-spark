"""Compare 20 graph replays at fixed random weights, routes and activations."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from check_hf_lane_experts import spec as prior
from hf_cli_suite import check

KERNEL = "2010a865c71bbfab78df6c853c81a1a9c145a61f"
BENCHMARK = "b3308c520c521bfafa3081f91ff5fff274518122977483ff5376e387ec97ece5"
REPORT = cli.REPORT.with_name("hf-pair-tables.json")
FAMILY = "AdaptiveLaneExperts."
SOURCE = {
    "up": "0a9dcafdf72847e1580bb276c5123b22ddd7caf101681ae8ffa2a75c24547ee0",
    "down": "d9dbd26711eab2cfc912b31b0c0b247e2a3a7a5d0a59b8a57b1daccb51428056",
}
ENCODED = {
    "up2": "95588e2ec70926b865167fa6dabfa77196a1ea5863f04347fecbc0cc7794822e",
    "down2": "7b20892c064d354052059a3d16c96b52082ba13a0ac4ae67d698b0922fc4fc4a",
    "up3": "4dfe9abcf06e09dcddb2736b92cbb37ae4b8e493e595d30ebdd0a5be8864a4f8",
    "down3": "edc107a0bb2f63516f9d9c7364664b9a9f17fe628cc3c5c051fc30321ef06541",
}
ROOTS = ("up2", "down2", "up3", "down3")
SUFFIX = ("_wide", "", "_stream", "_pair_wide", "_pair")


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    old = prior()
    check(
        SOURCE.keys() == {"up", "down"} and ENCODED.keys() == set(ROOTS),
        "Missing inputs",
    )
    words = set()
    params = {}
    for root in ROOTS:
        initial = old.params[FAMILY + root]
        width = initial["bits"]
        for end in SUFFIX:
            wide = end.endswith("_wide")
            pair = end.startswith("_pair")
            name = FAMILY + root + end
            fixture = old.params[FAMILY + root + ("_wide" if wide else "")]
            details = {**fixture, "source_sha256": SOURCE[root[:-1]]}
            if pair:
                details.update(pairs=True, input_sha256=ENCODED[root])
                details["bytes"] += (1024 if width == 2 and not wide else 4096) - 256
            if end == "_stream":
                details["stream"] = True
            params[name] = details
            words.add(details["input_sha256"])
    hashes = words | set(SOURCE.values())
    check(
        len(hashes) == 10
        and all(len(h) == 64 and h == bytes.fromhex(h).hex() for h in hashes),
        "Unexpected fixture overlap",
    )
    return {
        "lowbit": replace(
            old,
            report=REPORT,
            commit=KERNEL,
            benchmark=BENCHMARK,
            modes=dict.fromkeys(params, "cuda_graph"),
            params=params,
        )
    }


def verify(data, git):
    return cli.audit_rows(data, git, suites(), metadata(), 20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = cli.gather(a.capture, suites(), metadata())
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    times = verify(json.loads(a.output.read_text()), a.git)
    for root in ROOTS:
        rows = [times[FAMILY + root + suffix] for suffix in SUFFIX]
        print(
            root,
            *(round(median(row), 3) for row in rows),
            [round(x / y, 4) for x, y in zip(rows[-2], rows[-1], strict=True)],
        )


if __name__ == "__main__":
    main()
