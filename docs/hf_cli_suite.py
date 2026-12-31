"""Shared offline checks for GB10 benchmarks recorded with three HF CLI builds."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = "4bba8ae1dcd4aa65b15bd0e154690f50476e1b01"
CLI = {
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "bits": "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
}
TIMERS = ("wall", "device", "ref_wall", "ref_device")
DEVICES = {
    "gpu": "NVIDIA GB10",
    "backend": "CUDA 13.0",
    "torch_version": "2.14.1+cu130",
    "kernels_version": "0.20.0.dev0",
    "iterations": 25,
    "warmup": 5,
    "verified": True,
    "revision": "local",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def timers(row):
    check(row.keys() == set(TIMERS), "Incomplete timing")
    mid = {}
    for k, values in row.items():
        check(
            len(values) == DEVICES["iterations"]
            and all(
                type(t) in (float, int) and math.isfinite(t) and t > 0 for t in values
            ),
            "Invalid CLI timing",
        )
        mid[k] = statistics.median(values)
    return mid


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


@dataclass(frozen=True)
class Suite:
    package: str
    focus: str
    label: str
    report: Path
    commit: str
    benchmark: str
    lengths: dict
    modes: dict
    params: dict

    @property
    def environment(self):
        return {**DEVICES, "benchmark_sha": self.benchmark}

    def stable(self, data):
        """The 0.19.1 CLI reports eager wall time with no separate reference timer."""
        meta = data["machineInfo"]
        sha = data["kernelCommitSha"]
        check(
            meta["gpu"] == self.environment["gpu"]
            and meta["backend"] == self.environment["backend"]
            and meta["pytorchVersion"] == self.environment["torch_version"],
            "Different device",
        )
        check(
            data["benchmarkScriptSha"] == self.benchmark
            and len(sha) >= 7
            and self.commit.startswith(sha),
            "Changed release build",
        )
        return self.stable_times(data["results"])

    def stable_times(self, rows):
        result = {}
        for r in rows:
            name = r["workload"]
            check(
                name not in result and r["verified"] is True,
                "Repeated or invalid workload",
            )
            t = r["timingResults"]
            check(
                t["iterations"] == 25
                and all(
                    type(t[k]) in (float, int) and math.isfinite(t[k]) and t[k] > 0
                    for k in ("min_ms", "mean_ms", "max_ms")
                )
                and t["min_ms"] <= t["mean_ms"] <= t["max_ms"],
                "Bad eager timings",
            )
            result[name] = t
        check(result.keys() == self.modes.keys(), "Missing eager records")
        return result

    def normalize(self, data):
        keys = self.modes
        result = {}
        for row in data:
            name = row["benchmark"] + "." + row["workload"]
            check(
                name in keys
                and name not in result
                and json.dumps(row["params"], sort_keys=True)
                == json.dumps(self.params.get(name), sort_keys=True),
                "Missing, repeated or changed workload",
            )
            check(
                row["timing_mode"] == keys[name],
                "Unexpected fallback",
            )
            check(
                all(
                    row[k] == v and type(row[k]) is type(v)
                    for k, v in self.environment.items()
                ),
                "Unexpected software or status",
            )
            check(
                7 <= len(row["kernel_sha"]) <= 40
                and self.commit.startswith(row["kernel_sha"]),
                "Different package",
            )
            values = {k: row[k + "_samples_ms"] for k in TIMERS}
            mid = timers(values)
            for k, value in mid.items():
                check(row[k + "_median_ms"] == value, "Mismatched medians")
            for k in ("wall", "device"):
                check(
                    row[k + "_speedup"] == round(mid["ref_" + k] / mid[k], 4),
                    "Mismatched speedup",
                )
            result[name] = values
        check(result.keys() == keys.keys(), "Incomplete measurements")
        return result

    def header(self):
        return {
            "commit": self.commit,
            "cli": DEVELOPMENT,
            "release": "0.19.1",
            self.label: self.lengths,
            "hashes": CLI,
            "metadata": self.environment,
            "workloads": self.modes,
        }

    def collect(self, root):
        release = root / "stable"
        check((release / "ok").read_text().strip() == self.commit, "Wrong stable build")
        base = self.stable(json.loads((release / "timing.jsonl").read_text()))
        dump = {}
        for tag, sha in CLI.items():
            path = root / tag
            check((path / "runner").read_text().strip() == sha, "Changed HF runner")
            check(
                (path / "ok").read_text().strip() == self.commit,
                "Wrong measurement build",
            )
            d = read(path / "timing.jsonl")
            check(
                d == read(path / "records.jsonl"),
                "Different CLI and JSON Lines results",
            )
            dump[tag] = self.normalize(d)
        return {"header": self.header(), "samples_ms": dump, "release_ms": base}

    def verify(self, data, git):
        check(
            data.keys() == {"header", "samples_ms", "release_ms"}
            and json.dumps(data["header"], sort_keys=True)
            == json.dumps(self.header(), sort_keys=True),
            "Changed measurement context",
        )
        if git:
            payload = subprocess.check_output(
                [
                    "git",
                    "show",
                    self.commit + f":kernels/{self.package}/benchmarks/benchmark.py",
                ],
                cwd=ROOT,
            )
            check(
                hashlib.sha256(payload).hexdigest() == self.benchmark,
                "Changed benchmark script",
            )
        self.stable_times(
            [
                {"workload": name, "verified": True, "timingResults": t}
                for name, t in data["release_ms"].items()
            ]
        )
        tests = data["samples_ms"]
        check(tests.keys() == CLI.keys(), "Missing CLI")
        for name, table in tests.items():
            check(table.keys() == self.modes.keys(), "Different workloads")
            times = {k: timers(v) for k, v in table.items()}
            print(name, len(times), "verified")
            for label, n in self.lengths.items():
                path = times[self.focus + "." + label]
                print(
                    n,
                    round(path["ref_device"] * 1000, 3),
                    round(path["device"] * 1000, 3),
                    round(path["ref_device"] / path["device"], 3),
                )

    def main(self, description):
        p = argparse.ArgumentParser(description=description)
        p.add_argument("--capture", type=Path)
        p.add_argument("--git", action="store_true")
        p.add_argument("--output", type=Path, default=self.report)
        a = p.parse_args()
        if a.capture:
            data = self.collect(a.capture)
            self.verify(data, a.git)
            a.output.write_text(
                json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        self.verify(json.loads(a.output.read_text()), a.git)
