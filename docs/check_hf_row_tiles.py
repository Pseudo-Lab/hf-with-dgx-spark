"""Validate CUDA graph timings for one expert layer at three long job sizes."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "87865fed3b8ae14c1b585b4d4dde1e8ca127281f"
BENCHMARK = "2f37ce1340d3d8414727d0b593134731d87ad7e165cb94f01f48a6205c82286e"
REPORT = cli.REPORT.with_name("hf-row-tiles.json")
INPUTS = {
    "bf16_p16676": {
        "input_sha256": "68df76fe8835f1a6586936e418949095a7a97f08ddab804dab5fa18ea3be04ac",
        "reference_sha256": "bfd771a274ec22ee863c4a83d4d0e90283edfca575247d92bbcf6487c81b4125",
    },
    "bf16_p32257": {
        "input_sha256": "a976152f441a51ec5d2d5aef168a818243caa25d1baddc970e860a9efe5732b4",
        "reference_sha256": "2344bed75984bfc98fed702c467fa760b3ef93657df62859dbaf7e5bcb80ba6c",
    },
    "bf16_p8154": {
        "input_sha256": "6c34b8f9673ae8ebb3e57392be919b42b9c169b5bcc2d9ef9f51cdb7f3b816c2",
        "reference_sha256": "35e6f818b6178b59736f835df0a1921a74bcc989a909d0eead116e95a581c701",
    },
    "w3_p16676": {
        "input_sha256": "ec31e649860f4afb67b6f3fbbca4727c0d5949065b4474820221bce1df761660",
        "reference_sha256": "0f5f239e1cb328478083159c8890eb9a8e68b68af2077f96208b6a3920412088",
    },
    "w3_p32257": {
        "input_sha256": "60156f67bfd8b02e134050b84cb3fe4f42ab172b0b3262d5134660c8628a4447",
        "reference_sha256": "7589da7fb7c8db0fd23c37f255f833a3f55e147834f77c9ad313563ac8594c92",
    },
    "w3_p8154": {
        "input_sha256": "6ca8edeaa6490de5fd14865a4ca56cc93ddd096a82d986cbf5aa0dc0369117cd",
        "reference_sha256": "83875735ae82928a4a4aa4767f8169dd42807d22aa3b590b7165285feb729114",
    },
}
KEYS = {8154: "cut", 16676: "pp1", 32257: "32768-table"}
PATHS = (64, 96, 128)
LENGTHS = {f"{m}_p{n}": (m, n) for n in KEYS for m in ("bf16", "w3")}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def counts(git):
    root = REPORT.with_name("hf-prefill")
    measured = {}
    for worker in (
        "1-default",
        "2-fused",
        "3-staged",
        "4-staged",
        "5-fused",
        "6-default",
    ):
        prompt = json.loads((root / (worker + ".json")).read_text())["prompt"]
        for n, key in KEYS.items():
            s = prompt[key]["layer17"]
            check(measured.setdefault(n, s) == s, "Changed BF16 routing counts")
    if git:
        src = subprocess.check_output(
            [
                "git",
                "show",
                KERNEL + ":kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py",
            ],
            cwd=Path(__file__).resolve().parents[1],
        )
        check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Changed suite source")
        classes = {
            node.name: node
            for node in ast.parse(src).body
            if isinstance(node, ast.ClassDef)
        }

        def table(name):
            (x,) = [
                o.value
                for o in classes[name].body
                if isinstance(o, ast.AnnAssign) and o.target.id == "counts"
            ]
            return dict(zip(map(ast.literal_eval, x.keys), x.values, strict=True))

        shared = table("_ExpertPrefill")
        own = table("Qwen4RowTiles")
        check(own.keys() == KEYS.keys(), "Expected three registered lengths")
        for n, x in own.items():
            if n != 32257:
                check(
                    ast.unparse(x) == f"_ExpertPrefill.counts[{n}]",
                    "Expected shared routes",
                )
                x = shared[n]
            check(
                ast.literal_eval(x) == measured[n],
                "Different benchmark routing histogram",
            )
    out = {}
    for n, s in measured.items():
        b = bytes.fromhex(s)
        hist = [int.from_bytes(b[i : i + 2], "little") for i in range(0, len(b), 2)]
        check(
            len(hist) == 256 and max(hist) <= n and sum(hist) == 8 * n,
            "Wrong expert distribution",
        )
        out[n] = hist
    return out


def suites(git=False):
    params = {}
    cs = counts(git)
    check(INPUTS.keys() == LENGTHS.keys(), "Incomplete geometries")
    for field in ("input_sha256", "reference_sha256"):
        check(
            len({v[field] for v in INPUTS.values()}) == len(LENGTHS),
            "Expected distinct identities",
        )
    for group, (mode, n) in LENGTHS.items():
        hist = cs[n]
        meta = INPUTS[group]
        check(
            set(meta) == {"input_sha256", "reference_sha256"}
            and all(len(bytes.fromhex(s)) == 32 for s in meta.values()),
            "Missing fingerprint",
        )
        for w in PATHS:
            params[f"Qwen4RowTiles.{group}_r{w}"] = meta | {
                "rows": n * 8,
                "tokens": n,
                "weights": mode,
                "width": w,
                "layer": 17,
                "experts": sum(c > 0 for c in hist),
                "output_elements": 2048 * n,
                "jobs": [
                    sum((c + w - 1) // w for c in hist if c > threshold)
                    for threshold in (80, 32)
                ],
            }
    return {
        "lowbit": Suite(
            "gb10-qwen4-lowbit",
            "",
            "",
            REPORT,
            KERNEL,
            BENCHMARK,
            {},
            dict.fromkeys(params, "cuda_graph"),
            params,
        )
    }


def capture(folder):
    data = cli.gather(folder, suites(), metadata())
    data["power"] = {}
    for run in cli.RUNS:
        raw = cli.read(folder / run / "lowbit" / "records.jsonl")
        data["power"][run] = {
            r["workload"]: {
                "limited": r["gpu_throttled"],
                "reasons": r["hardware"]["clock_event_reasons"],
            }
            for r in raw
        }
    return data


def verify(data, git):
    core = dict(data)
    state = core.pop("power")
    result = cli.audit_rows(core, git, suites(git), metadata(), 18)
    check(state.keys() == set(cli.RUNS), "Missing power data")
    for run, states in state.items():
        check(
            states.keys() == {r["workload"] for r in data["rows"][run]["lowbit"]},
            "Wrong events",
        )
        for item in states.values():
            check(
                item.keys() == {"limited", "reasons"}
                and item["reasons"] in ([], ["sw_power_cap"])
                and item["limited"] is bool(item["reasons"]),
                "Unreviewed clock event",
            )
    return result


def comparisons(data):
    results = {}
    for group in LENGTHS:
        matrix = []
        paired_control = []
        limited = {w: [] for w in PATHS}
        for run in cli.RUNS:
            rows = {r["workload"]: r for r in data["rows"][run]["lowbit"]}
            samples = [rows[f"{group}_r{m}"]["device_samples_ms"] for m in PATHS]
            matrix.append([1000 * sum(x) / len(x) for x in samples])
            control = rows[f"{group}_r128"]["ref_device_samples_ms"]
            paired_control.append(sum(control) / sum(samples[-1]))
            for w in PATHS:
                if data["power"][run][f"{group}_r{w}"]["limited"]:
                    limited[w].append(run)
        baseline = [median(s) for s in zip(*matrix, strict=True)]
        summary = {}
        for i, j in ((0, 1), (1, 2), (0, 2)):
            ratios = [s[i] / s[j] for s in matrix]
            summary[f"{i}_to_{j}"] = {
                "speed": baseline[i] / baseline[j],
                "paired": ratios,
                "wins": sum(x > 1 for x in ratios),
            }
        results[group] = {
            "us": baseline,
            "paired": summary,
            "control": paired_control,
            "limited": limited,
        }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = capture(a.capture)
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    data = json.loads(a.output.read_text())
    verify(data, a.git)
    print(json.dumps(comparisons(data), indent=2))


if __name__ == "__main__":
    main()
