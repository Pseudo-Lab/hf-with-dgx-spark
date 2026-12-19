"""Reconstruct the decisions on 480 eager BF16 workloads without loading PyTorch."""

import argparse
import json
from pathlib import Path

import check_hf_graph_records as graph
import check_hf_patches as hf

HERE = Path(__file__).resolve().parent
OUT = graph.REPORT.with_name("hf-eager-output.json")
RUNNER = "c209acda16849091d2aeeff6595d944c827b1dcd29f6027535bb1844620e8e54"
CLI = {
    "stock": "eb69a396fa3fa657700437fe0c5bfae5d7ea6a46d32f6f5e1f9c487f24ba3ec7",
    "bits": "6a4b700e051fdb24e12771eee4465e86952be8d6df7ab6982b7bff680246bc0c",
    "guard": "1dce81e85526607b6910e075e9b5a3825daf342fbf3062f7cc2431359267d932",
    "both": "f8afecfac25be6590d515daf8ce2101e9481cdd3ab60178b5c3c362dc87af8dc",
}
DIGESTS = {
    "stock": [
        "efbb40a281835a7117b6d7352287b67eaa54981dd16c5d1ee7df7b325d58e5a4",
        "93476610760d1e4ec89b7debeb3b692834b30cea94016c95f027e24cdc043a55",
        "ba88e7e1dfbd9779f3b2a8c6922eba84e26bac641fe44eddfdc87b30f60b28b9",
    ],
    "bits": [
        "a562c730511bfd30b0443ecbd34235392b135a139db1bbf0c8cc2a29cb6ebafa",
        "38de4ff990ab46a5b7eb8e4088b8fef18087e5e957d32a67d2556f09f3e82c9d",
        "8b404b94efd93c622e2cb420e417237f6e90c00c1b5687a72cb6d24ce02f03c0",
    ],
    "guard": [
        "0f83a4f7a00c31156a0d0ba23ce5fbedaedea6cf7cf4301b3ed2d3ce764eec5e",
        "93476610760d1e4ec89b7debeb3b692834b30cea94016c95f027e24cdc043a55",
        "6e445f42edb624fe14de5f0d2155b8ac1eef1eeb65df0c9619d13210ad434175",
    ],
    "both": [
        "02ca7faff3d5877e8a093899f1baeb04837e6cc9626b0b816fc77985536356ee",
        "38de4ff990ab46a5b7eb8e4088b8fef18087e5e957d32a67d2556f09f3e82c9d",
        "000e30c256af300cced5ed10e7c61d2a93ec4d00181d0900be6f98a348aa1f62",
    ],
}
STABLE = {
    "stock": [
        "031d63b256f70607135a27d7c0b903142f303bcf0ac66a15765b19407f66c16d",
        "da467b2a1cb92eb3ae6b0a0b70a96b3d84f3efe3853f90afdce3774e2787644d",
    ],
    "bits": [
        "5853ab7f3f33d82c32110540acb1f184efe0d9bb755a8768ded3267d7d308b76",
        "425c4623406cd2b3c0e7298e2b549589f3dc51fceeb04c34145cda716ab72e6e",
    ],
}
STABLE_CLI = {
    "bits": "d4bd5e7f5da98635222b94ca92cd9e4fddc7246e919f151d3544fe5f8a6563db",
    "bits-snap": "10c0c5c3a85350c2548d340e32138f8e88bf628ba0f9418c3141cf915f696f26",
    "stock": "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
    "stock-snap": "fa6076370c994e19b2eabd705144a47d435a15f924a3d11f5d8a986a2a87fff1",
}
MODES = ("independent", "same", "overlap", "transpose", "rebind")
DEVICES = ("cpu", "cuda")


def patches(checkouts):
    for label, want in DIGESTS.items():
        exact = label in ("bits", "both")
        order = ["bitwise"] if exact else []
        if label in ("guard", "both"):
            order.append("replay")
            if exact:
                order.append("replay-exact")
        order.append("snapshot-exact" if exact else "snapshot")
        files = {
            "benchmark-" + k: (HERE / f"benchmark-{k}.diff").read_bytes() for k in order
        }
        if hf.digest(files) != want[0]:
            raise ValueError(f"Changed patch set for {label}")
        for checkout in checkouts:
            root = checkout.resolve()
            rev = hf.git(root, "rev-parse", "--verify", "HEAD").decode("ascii").strip()
            if rev == hf.STABLE and label not in STABLE:
                continue
            if rev not in (hf.FIRST, hf.NEXT, hf.STABLE):
                raise ValueError(f"Untested revision {rev}")
            observed = hf.patched(root, rev, files, hf.paths(files))
            if list(observed) != (STABLE[label] if rev == hf.STABLE else want[1:]):
                raise ValueError(f"Changed patch output for {label}")


def expected(device, label, fixed, stable=False):
    exact = label in ("bits", "both")
    timers = ["_time_fn"] * 2
    if device == "cuda":
        timers += ["_time_fn_device"] * 2
    if stable:
        timers = []
        cli = STABLE_CLI[label + ("-snap" if fixed else "")]
    else:
        cli = (CLI if fixed else graph.CLI_HASHES)[label]
    rows = []
    for mode in MODES:
        for case, value in (
            ("equal", "3f80"),
            ("large", "3fa0"),
            ("ulp", "3f81"),
            ("zero", "8000"),
        ):
            fault = case == "large" or (case in ("ulp", "zero") and exact)
            reject = fault and (fixed or mode == "independent")
            rows.append(
                {
                    "mode": mode,
                    "case": case,
                    "observed": value,
                    "reference": "0000" if case == "zero" else "3f80",
                    "rejected": reject,
                    "timers": [] if reject else timers,
                }
            )
    return {
        "torch": "2.14.1+cu130",
        "device": device,
        "snapshot": fixed,
        "bitwise": exact,
        "script": RUNNER,
        "cli": cli,
        "rows": rows,
    }


def scenarios():
    for device in DEVICES:
        for stable in (False, True):
            for label in STABLE if stable else CLI:
                for fixed in (False, True):
                    key = (
                        ("stable/" if stable else "")
                        + device
                        + "-"
                        + label
                        + ("-snap" if fixed else "")
                    )
                    yield key, (device, label, fixed, stable)


def collect(root):
    return {
        "revisions": [hf.NEXT, hf.STABLE],
        "runs": {key: graph.read(root / (key + ".json")) for key, _ in scenarios()},
    }


def verify(data, devices=DEVICES):
    if graph.file_hash(HERE / "check_hf_snapshot_output.py") != RUNNER:
        raise ValueError("Changed benchmark")
    target = {
        "revisions": [hf.NEXT, hf.STABLE],
        "runs": {k: expected(*args) for k, args in scenarios() if args[0] in devices},
    }
    if json.dumps(target, sort_keys=True) != json.dumps(data, sort_keys=True):
        raise ValueError("Wrong eager verification decision, value, timer or source")
    return sum(len(row["rows"]) for row in data["runs"].values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, action="append", default=[])
    p.add_argument("--record", type=Path, default=OUT)
    p.add_argument("--collect", type=Path)
    a = p.parse_args()
    patches(a.checkout)
    result = collect(a.collect) if a.collect else graph.read(a.record)
    print("Verified", verify(result), "eager cases")
    if a.collect:
        with a.record.open("x") as out:
            out.write(json.dumps(result, indent=2) + "\n")
