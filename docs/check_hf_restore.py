"""Rebuild the synthetic BF16 words and validate all three HF CLI reports."""

import hashlib
import struct

from check_hf_sparse import PrefillSuite
from check_hf_sparse import spec as previous
from hf_cli_suite import ROOT, check

OUTPUT = ROOT / "reports/qwen4-gb10/gb10-01/hf-delta-restore.json"
KERNEL = "dc585f06aeb370531094799ddd27a51317e12454"
BENCHMARK = "cbd191956b24841acee9fbb7c538ee105be69758b2d8e38394c65642fbe25321"
CASES = {
    "all_bits": (512, -1),
    "limit": (512, 32),
    "medium": (7872, 256),
    "dense": (30400, 0),
    "exceptions": (30400, 256),
}


def expected(rows, step):
    words = [0x3500 + (i & 2047) + ((i >> 11) << 15) for i in range(4096)]
    h = hashlib.sha256()
    first = 0
    count = 0
    if step < 0:
        # All 65536 BF16 encodings. Exactly two intervals of 2048 are inline.
        h.update(struct.pack("<65536H", *range(65536)))
        count = 65536 - 4096
        first = 16
    elif step:
        count = rows * 4096 // step
        words[::step] = [0x8000] * (4096 // step)
    one = struct.pack("<4096H", *words)
    # Bound memory independently of the experiment size.
    for start in range(first, rows, 128):
        h.update(one * min(128, rows - start))
    return {
        "rows": rows,
        "width": 4096,
        "exception_stride": step,
        "exception_count": count,
        "raw_bytes": rows * 8192,
        "packed_bytes": rows * 6144 + count * 4,
        "bits_sha256": h.hexdigest(),
    }


def spec():
    original = previous()
    modes = dict(original.modes)
    params = dict(original.params)
    focus = "Qwen4DeltaRestore"
    lengths = {}
    for case, (rows, step) in CASES.items():
        name = focus + "." + case
        lengths[case] = rows
        modes[name] = "cuda_graph"
        params[name] = expected(rows, step)
    check(len(modes) == 36, "Missing or repeated workload")
    return PrefillSuite(
        original.package,
        focus,
        "prefix_rows",
        OUTPUT,
        KERNEL,
        BENCHMARK,
        lengths,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
