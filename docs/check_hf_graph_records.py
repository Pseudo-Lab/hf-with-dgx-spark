"""Check the GB10 eager/replay experiment and optionally apply its patches to copies."""

import argparse
import hashlib
import json
from pathlib import Path

import check_hf_patches as hf

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "reports/qwen4-gb10/gb10-01/hf-replay.json"
SOURCE = "kernels/src/kernels/_internals/cli/benchmark.py"
RUNNER_HASH = "a3ffadb0e33c3d4cdb720163a86512d827c7bb7799b753d4c3aced15e22c691c"
CLI_HASHES = {
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "bits": "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
    "guard": "27bd89a82a00008275843a30b93b38db77cc6bde93031d95e0992b6f3d50e9ec",
    "both": "20ce22790491f49e674d55cb817a41b70606355c3a558e0b44ec70dd250d95c1",
}
PLANS = {
    "guard": (
        ("replay",),
        "124022f00d213ea6214f2344bc085f3b98dd72381037fffef3c72fc127e690a3",
        "93476610760d1e4ec89b7debeb3b692834b30cea94016c95f027e24cdc043a55",
        "f4fd8c60d7d4f656dea35f03f8b6a9234fd52bb4537a4d5bd93bc5a21d3daa48",
    ),
    "both": (
        ("bitwise", "replay", "replay-exact"),
        "62909277fe38ea32645901f73be047f0598c3169cebc8eb69b26c74e581b13b7",
        "38de4ff990ab46a5b7eb8e4088b8fef18087e5e957d32a67d2556f09f3e82c9d",
        "6e50414769f9c25137f2e34f96b5fd5d66708f72f00991bb1c1715c8ac668f36",
    ),
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_patches(checkouts):
    for label, (order, want, before, after) in PLANS.items():
        patches = {
            "benchmark-" + k: (HERE / f"benchmark-{k}.diff").read_bytes() for k in order
        }
        if hf.digest(patches) != want:
            raise ValueError(f"Changed patch set for {label}")
        files = hf.paths(patches)
        for checkout in checkouts:
            root = checkout.resolve()
            rev = hf.git(root, "rev-parse", "--verify", "HEAD").decode("ascii").strip()
            if rev not in (hf.FIRST, hf.NEXT):
                raise ValueError(f"Untested revision {rev}")
            if hf.patched(root, rev, patches, files) != (before, after):
                raise ValueError(f"Unexpected result for {label} on {rev}")


def expected(label):
    """Represent each observed BF16 value by its 16-bit encoding."""
    rows = []
    guarded = label in ("guard", "both")
    for exact in (False, True) if label in ("bits", "both") else (False,):
        for fault, value in (
            ("none", "3f80"),
            ("large", "3fa0"),
            ("ulp", "3f81"),
            ("zero", "8000"),
        ):
            for shared in (False, True):
                rows.append(
                    {
                        "fault": fault,
                        "exact": exact,
                        "graph": True,
                        "shared": shared,
                        "observed": value,
                        "expected": "0000" if fault == "zero" else "3f80",
                        "rejected": guarded
                        and (fault == "large" or (exact and fault in ("ulp", "zero"))),
                    }
                )
        rows.append(
            {
                "fault": "large",
                "exact": exact,
                "graph": False,
                "shared": False,
                "observed": "3f80",
                "expected": "3f80",
                "rejected": False,
            }
        )
    return {
        "device": "NVIDIA GB10",
        "torch": "2.14.1+cu130",
        "calls": 10,
        "records": rows,
    }


def unique(pairs):
    out = dict(pairs)
    if len(pairs) != len(out):
        raise ValueError("Duplicate record key")
    return out


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=unique)


def collect(base):
    return {
        "revision": hf.NEXT,
        "runner_sha256": file_hash(base / "check_hf_replay.py"),
        "cli_sha256": {k: file_hash(base / k / SOURCE) for k in CLI_HASHES},
        "runs": {k: read(base / f"{k}.json") for k in CLI_HASHES},
    }


def verify(data):
    if file_hash(HERE / "check_hf_replay.py") != RUNNER_HASH:
        raise ValueError("Changed replay experiment")
    want = {
        "revision": hf.NEXT,
        "runner_sha256": RUNNER_HASH,
        "cli_sha256": CLI_HASHES,
        "runs": {name: expected(name) for name in CLI_HASHES},
    }
    # Typed comparison also rejects integers substituted for booleans.
    if json.dumps(data, sort_keys=True) != json.dumps(want, sort_keys=True):
        raise ValueError("Wrong replay outcome, mode, bits or source")
    for k, run in data["runs"].items():
        rows = run["records"]
        print(f"{k}: {sum(r['rejected'] for r in rows)} rejected in {len(rows)} calls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, action="append", default=[])
    parser.add_argument(
        "--collect",
        type=Path,
        help="parent of four raw JSON files and their source trees",
    )
    parser.add_argument("--record", type=Path, default=REPORT)
    args = parser.parse_args()
    check_patches(args.checkout)
    data = collect(args.collect) if args.collect else read(args.record)
    verify(data)
    if args.collect:
        with args.record.open("x") as dest:
            dest.write(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
