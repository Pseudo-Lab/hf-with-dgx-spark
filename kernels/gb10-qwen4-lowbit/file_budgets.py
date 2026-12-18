"""Compare whole-file storage with a common Qwen4 denominator, offline by default."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import budgets
import evidence as ev
import plans

OUT = ev.OUT.parent / "file-budgets"
SNAPSHOT = "f25874a60d0c788f07b93492496ec53d4291a01c0abd7ee7e299a22fcfa11fff"
MOMENTS = "446d1b3d515d53936eb728eae13d64199b3263332f59936d2b54e49dfa435b54"
VQ = "qwen4_vq64_fused.gguf"
RES = "Qwen4-35B-A3B-VQ64-res8d16.bin"
FILES = {
    "GetAwen/VQ64": [VQ],
    "GetAwen/VQ64+residual": [VQ, RES],
    "Basalt/STQ-2.500": ["Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt"],
    "Basalt/STQ-2.750": ["Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt"],
    "Basalt/STQ-3.000": ["Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt"],
    "Hadrian/Single-GPU": ["Hadrian-Qwen4-35B-A3B-Single-GPU.aether"],
}


def check_hub(repo):
    """Only download README.md. Large-blob sizes and digests come from Hub metadata."""
    from huggingface_hub import HfApi, hf_hub_download

    name = repo["model"]
    rev = repo["commit"]
    info = HfApi(token=False).model_info(name, revision=rev, files_metadata=True)
    ev.check(info.sha == rev, "Unexpected Hub revision")
    table = {s.rfilename: s for s in info.siblings}
    for filename, size, digest in repo["files"]:
        blob = table[filename]
        ev.check(
            blob.size == size and blob.lfs and blob.lfs.sha256 == digest,
            "Changed Hub blob",
        )
    readme = Path(hf_hub_download(name, "README.md", revision=rev, token=False))
    ev.check(
        sha256(readme.read_bytes()).hexdigest() == repo["card_sha256"],
        "Changed model card",
    )


def inventory(repos):
    raw = json.dumps(
        repos, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    ev.check(sha256(raw).hexdigest() == SNAPSHOT, "Different public file metadata")
    files = {}
    for repo in repos:
        ev.sha(repo["card_sha256"])
        for name, n, digest in repo["files"]:
            ev.sha(digest)
            ev.check(
                name not in files and type(n) is int and n > 0,
                "Duplicate file or bad length",
            )
            files[name] = n
    ev.check(
        set(files) == {name for v in FILES.values() for name in v},
        "Unexpected public file",
    )
    return files


def row(n):
    cap = budgets.PARAMETERS
    ev.check(
        type(n) is int and n > 0 and cap == 55_964_637_040,
        "Wrong length or denominator",
    )
    return {
        "bytes": n,
        "equivalent_bits": 8 * n / cap,
        "gib": n / 2**30,
        "above_3bit_bytes": n - 3 * cap // 8,
        "above_4bit_bytes": n - 4 * cap // 8,
    }


def report(repos, records=ev.OUT):
    amounts = inventory(repos)
    ev.check(
        ev.fingerprint(ev.read(records / "moment-costs.json")) == MOMENTS,
        "Changed weights-only allocation",
    )
    out = {"parameters": budgets.PARAMETERS, "files": {}, "weights": {}}
    for label, parts in FILES.items():
        out["files"][label] = {"parts": parts, **row(sum(amounts[k] for k in parts))}
    for profile in ("trellis-small", "trellis-fit3", "trellis-mid"):
        options, b = plans.layout(profile, records)
        expert = b["expert_codes_bytes"] + b["expert_metadata_bytes"]
        total = expert + b["ple_bytes"] + b["packed_linear_bytes"] + b["other_bytes"]
        ev.check(
            options["trellis"]
            and options["group"] == 128
            and total == b["model_bytes"]
            and b["model_bpw"] == 8 * total / budgets.PARAMETERS
            and b["expert_bpw"] == 8 * expert / budgets.EXPERTS,
            "Inconsistent local budget",
        )
        out["weights"][profile] = {
            **row(total),
            "ple_bytes": b["ple_bytes"],
            "expert_bytes": expert,
            "expert_bpw": b["expert_bpw"],
            "other_bytes": total - expert - b["ple_bytes"],
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument(
        "--hub",
        action="store_true",
        help="Also read the pinned public metadata and model cards",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    records = ev.read(args.folder / "snapshots.json")
    data = report(records)
    if args.hub:
        for repo in records:
            check_hub(repo)
    text = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    )
    path = args.folder / "summary.json"
    if args.write:
        path.write_bytes(text.encode())
    ev.check(path.read_bytes() == text.encode(), "Unexpected file size table")
    for group in ("files", "weights"):
        for name, metric in data[group].items():
            print(name, metric["bytes"], round(metric["equivalent_bits"], 6))
