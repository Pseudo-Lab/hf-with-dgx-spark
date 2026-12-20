"""Audit all GB10 benchmark workloads on one build with three offline HF clients."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import check_hf_patches as hf
from check_hf_benchmark import workload_records
from hf_cli_suite import DEVICES, ROOT, check

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-release.json"
COMMIT = "3359d0df25ebad1c7b413d5c1a8a96fd6821502c"
SCRIPTS = {
    "gb10-binary-draft": "db8978478a150e1f59904ee215cdc65c5586d4bcfc3584a9abba699f7a3d2a4f",
    "gb10-qwen4-attention": "ea86a38d75a5a537d90dfc1a08991adf29b9d986253626483f37567fd88e6f0d",
    "gb10-qwen4-lowbit": "f0a33681c16e93e474d55dc8781af5310660659de1183300766e50bd625d4a98",
    "gb10-rmsnorm-gated": "f3232d61f3fed7cb3c82d81587796655b600dd779f74a86f8eea660e99c2ef5a",
}
METHODS = "f8ef78ee5b8733f95b8f0617f335b56be5cb27241b04802dd6b9a0b8f979be9c"
RUNNERS = {
    "stable": "0.19.1",
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "exact": "f8afecfac25be6590d515daf8ce2101e9481cdd3ab60178b5c3c362dc87af8dc",
}
ORDER = (
    "benchmark-bitwise",
    "benchmark-snapshot-exact",
    "benchmark-replay",
    "benchmark-replay-exact",
)
PATCHES = "a2e4d16e9630921a1b5603065d9633ff5cbfdc8a084b30dfbf252112900f2a98"
FILES = (
    "38de4ff990ab46a5b7eb8e4088b8fef18087e5e957d32a67d2556f09f3e82c9d",
    "000e30c256af300cced5ed10e7c61d2a93ec4d00181d0900be6f98a348aa1f62",
)
HOST = {k: DEVICES[k] for k in ("gpu", "backend", "torch_version")}
ITERS = 3


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def unique(items):
    out = dict(items)
    check(len(out) == len(items), "Duplicate JSON key")
    return out


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def confirm(git, checkout=None):
    patches = {n: (hf.DOCS / (n + ".diff")).read_bytes() for n in ORDER}
    check(hf.digest(patches) == PATCHES, "Different verification patches or order")
    if checkout is not None:
        check(
            hf.patched(checkout, hf.TORCH216, patches, hf.paths(patches)) == FILES,
            "Changed set of patched sources",
        )
    if git:
        for package, expected in SCRIPTS.items():
            source = subprocess.check_output(
                [
                    "git",
                    "show",
                    COMMIT + ":kernels/" + package + "/benchmarks/benchmark.py",
                ],
                cwd=ROOT,
            )
            check(
                hashlib.sha256(source).hexdigest() == expected,
                "Changed benchmark script",
            )


def discover(packages):
    """Run only on trusted local build scripts in the exact Python environment."""
    from kernels._internals.cli import benchmark

    check(
        hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest()
        == RUNNERS["exact"],
        "Select the pinned local patches",
    )
    methods = {}
    for key, expected in SCRIPTS.items():
        build = packages / key / "build"
        script = build / "benchmarks/benchmark.py"
        check(
            hashlib.sha256(script.read_bytes()).hexdigest() == expected,
            "Build script differs",
        )
        names = {}
        for cls in benchmark.discover_benchmark_classes(script, build):
            check(cls.bitwise_verification is True, "Missing bitwise opt-in")
            for name in dir(cls):
                if not (name.startswith("benchmark_") and callable(getattr(cls, name))):
                    continue
                part = name.removeprefix("benchmark_")
                case = cls.__name__ + "." + part
                check(
                    part
                    and case not in names
                    and "benchmark_" not in part
                    and callable(getattr(cls, "verify_" + part, None)),
                    "Invalid or unverified benchmark",
                )
                names[case] = "cuda_graph" if cls.cuda_graph else "eager"
        methods[key] = names
    check(digest(methods) == METHODS, "Unexpected workload inventory")
    return methods


def header():
    return {
        "commit": COMMIT,
        "scripts": SCRIPTS,
        "upstream": hf.TORCH216,
        "runners": RUNNERS,
        "patches": list(ORDER),
        "patch_digest": PATCHES,
        "host": HOST,
        "iterations": ITERS,
        "warmup": 1,
    }


def positive(value):
    return type(value) in (int, float) and value > 0 and math.isfinite(value)


def normalize(text, mirror, client, package, expected):
    modern = client != "stable"

    def lines(blob):
        return [
            json.loads(row, object_pairs_hook=unique)
            for row in blob.splitlines()
            if row.strip()
        ]

    if modern:
        raw = lines(text)
        check(digest(raw) == digest(lines(mirror)), "CLI and JSON Lines differ")
    else:
        raw = json.loads(text, object_pairs_hook=unique)["results"]
    rows = list(workload_records(text, modern))
    check(
        len(rows) == len(raw) == len(expected)
        and {r[5] for r in rows} == expected.keys(),
        "Missing or duplicate workloads",
    )
    times = {}
    for row, data in zip(rows, raw, strict=True):
        gpu, backend, torch, rev, script, key, ok, mode, n, wall = row
        check(
            (gpu, backend, torch) == tuple(HOST.values())
            and len(rev) >= 7
            and COMMIT.startswith(rev)
            and script == SCRIPTS[package],
            "Changed device or sources",
        )
        check(
            ok is True
            and mode == (expected[key] if modern else "eager")
            and type(n) is int
            and n == ITERS
            and positive(wall),
            "Unverified workload, changed mode or invalid timing",
        )
        entry = {"verified": ok, "mode": mode, "wall_mean_ms": wall}
        if modern:
            check(
                data["warmup"] == 1
                and type(data["warmup"]) is int
                and data["kernels_version"] == DEVICES["kernels_version"]
                and data["revision"] == "local",
                "Mismatched client or warmup",
            )
            entry["params_sha256"] = digest(data["params"])
            for col in ("device", "ref_device"):
                samples = data[col + "_samples_ms"]
                check(
                    len(samples) == ITERS
                    and all(map(positive, samples))
                    and statistics.median(samples) == data[col + "_median_ms"],
                    "Invalid device samples",
                )
                entry[col + "_ms"] = samples
        times[key] = entry
    return times


def collect(folder):
    methods = read(folder / "manifest.json")
    check(digest(methods) == METHODS, "Different manifest")
    records = {}
    for client, runner in RUNNERS.items():
        runs = {}
        for package, names in methods.items():
            part = folder / client / package
            other = None
            if client != "stable":
                check(
                    (part / "runner").read_text().strip() == runner,
                    "Unexpected CLI implementation",
                )
                other = (part / "records.jsonl").read_text()
            runs[package] = normalize(
                (part / "timing.jsonl").read_text(), other, client, package, names
            )
        records[client] = runs
    return {"header": header(), "methods": methods, "records": records}


def verify(data):
    check(
        data.keys() == {"header", "methods", "records"}
        and digest(data["header"]) == digest(header())
        and digest(data["methods"]) == METHODS,
        "Wrong header or manifest",
    )
    records = data["records"]
    check(records.keys() == RUNNERS.keys(), "Missing client")
    summary = {}
    common = {"verified", "mode", "wall_mean_ms"}
    parameters = {}
    for client, packages in records.items():
        check(packages.keys() == SCRIPTS.keys(), "Missing package")
        count = graphs = 0
        for name, rows in packages.items():
            names = data["methods"][name]
            check(rows.keys() == names.keys(), "Unexpected workload set")
            for key, item in rows.items():
                expected = "eager" if client == "stable" else names[key]
                check(
                    isinstance(item, dict)
                    and item.keys() >= common
                    and item["verified"] is True
                    and item["mode"] == expected
                    and positive(item["wall_mean_ms"]),
                    "Failed verification or graph fallback",
                )
                if client == "stable":
                    check(item.keys() == common, "Unexpected eager data")
                else:
                    check(
                        item.keys()
                        == common | {"params_sha256", "device_ms", "ref_device_ms"},
                        "Incomplete development data",
                    )
                    stamp = item["params_sha256"]
                    check(
                        type(stamp) is str
                        and len(stamp) == 64
                        and all(c in "0123456789abcdef" for c in stamp)
                        and stamp == parameters.setdefault((name, key), stamp),
                        "Changed input parameters",
                    )
                    for col in ("device_ms", "ref_device_ms"):
                        values = item[col]
                        check(
                            type(values) is list
                            and len(values) == ITERS
                            and all(map(positive, values)),
                            "Invalid sample",
                        )
                count += 1
                graphs += int(expected == "cuda_graph")
        summary[client] = {"verified": count, "graphs": graphs}
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--checkout",
        type=Path,
        help="HF kernels checkout containing the pinned revision",
    )
    p.add_argument("--output", type=Path, default=REPORT)
    task = p.add_mutually_exclusive_group()
    task.add_argument(
        "--discover",
        type=Path,
        help="Trusted KREW kernels directory with four local builds",
    )
    task.add_argument("--capture", type=Path, help="Raw CLI results")
    args = p.parse_args()
    confirm(args.git, args.checkout)
    if args.discover:
        data = discover(args.discover.resolve())
        print(json.dumps(data, indent=2, sort_keys=True))
        return
    if args.capture:
        data = collect(args.capture)
        verify(data)
        args.output.write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    for name, counts in verify(read(args.output)).items():
        print(name, counts)


if __name__ == "__main__":
    main()
