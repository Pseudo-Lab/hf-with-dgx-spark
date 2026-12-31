"""Reproduce 72 named comparisons on one pinned build under both HF selectors."""

import argparse
import json
import statistics
from pathlib import Path

import check_hf_focus as cli
import check_hf_release as release
import hf_graph_results as graphs
from hf_cli_suite import Suite, check

REPORT = release.REPORT.with_name("hf-consistency.json")
SECOND = release.REPORT.with_name("hf-release-repeat.json")
PACKS = ("attention", "lowbit")


def package(key):
    return "gb10-qwen4-" + key


def metadata():
    return {
        **cli.metadata(),
        "kernel": release.COMMIT,
        "benchmark": {k: release.SCRIPTS[package(k)] for k in PACKS},
    }


def suites(first):
    """Reuse only fingerprints in the pinned release, never earlier timings."""
    specs = {}
    params = {key: {} for key in PACKS}
    for key, family, keys, left, right in graphs.PAIRS:
        prior = release.read(graphs.SOURCES / f"hf-{key}.json")
        ((group, rows),) = prior["rows"][cli.RUNS[0]].items()
        check(group in PACKS, "Unexpected package")
        candidates = {expr.format(k) for expr in (left, right) if expr for k in keys}
        for row in rows:
            name = family + "." + row["workload"]
            check(
                row["benchmark"] == family
                and row["workload"] in candidates
                and name not in params[group],
                "Bad workload",
            )
            candidates.remove(row["workload"])
            reference = first["records"]["exact"][package(group)][name]
            check(
                release.digest(row["params"]) == reference["params_sha256"]
                and reference["mode"] == "cuda_graph",
                "Stale workload configuration",
            )
            params[group][name] = row["params"]
        check(not candidates, "Omitted comparison")
    for k, n in zip(PACKS, (45, 86), strict=True):
        check(len(params[k]) == n, "Wrong workload count")
        specs[k] = Suite(
            package(k),
            "",
            "",
            REPORT,
            release.COMMIT,
            release.SCRIPTS[package(k)],
            {},
            dict.fromkeys(params[k], "cuda_graph"),
            params[k],
        )
    return specs


def compare(data, first, second):
    """Match candidate to comparator by name, including same-row references."""
    short = release.compare(first, second)
    changed = {
        name
        for key in ("exact", "stock")
        for name in short[key]["comparisons"]["reversals"]
    }
    rows = {}
    for run in cli.RUNS:
        rows[run] = {
            row["benchmark"] + "." + row["workload"]: row
            for group in data["rows"][run].values()
            for row in group
        }
    results = {}
    for _, family, keys, left, right in graphs.PAIRS:
        for key in keys:
            name = family + "." + right.format(key)
            base = family + "." + left.format(key) if left else name
            samples = "device_samples_ms" if left else "ref_device_samples_ms"
            a = [statistics.fmean(rows[run][base][samples]) for run in cli.RUNS]
            b = [
                statistics.fmean(rows[run][name]["device_samples_ms"])
                for run in cli.RUNS
            ]
            ratios = [prior / candidate for prior, candidate in zip(a, b, strict=True)]
            results[name] = {
                "prior_us": 1000 * statistics.median(a),
                "candidate_us": 1000 * statistics.median(b),
                "ratio": statistics.median(a) / statistics.median(b),
                "wins": sum(s > 1 for s in ratios),
                "losses": sum(s < 1 for s in ratios),
                "short_reversal": name in changed,
                "ratios": ratios,
            }
    check(len(results) == 72 and changed <= results.keys(), "Missing pairs")
    return results


def verify(data, git):
    first = release.read(release.REPORT)
    second = release.read(SECOND)
    cli.audit_rows(data, git, suites(first), metadata(), 131)
    return compare(data, first, second)


def table(results):
    """Show all families, then every reversal under either timing budget."""

    def counts(rows):
        yes = sum(row["wins"] == 4 for row in rows)
        no = sum(row["losses"] == 4 for row in rows)
        return f"{len(rows)} | {yes} | {no} | {len(rows) - yes - no}"

    lines = [
        "| 연산군 | 비교 쌍 | 후보 4승 | 기존 4승 | 그 밖의 결과 |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, family, keys, _, right in graphs.PAIRS:
        subset = [results[family + "." + right.format(key)] for key in keys]
        lines.append(f"| {family.removeprefix('Qwen4')} | {counts(subset)} |")
    lines.append(f"| 합계 | {counts(list(results.values()))} |")
    lines.extend(
        [
            "",
            "| 후보 작업 | 짧은 측정에서 역전 | 일반 A | 비트 A | 비트 B | 일반 B | 종합 배율 | 후보 우세 |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in sorted(results.items()):
        if not row["short_reversal"] and 4 in (row["wins"], row["losses"]):
            continue
        short = "있음" if row["short_reversal"] else "없음"
        ratios = " | ".join(f"{v:.3f}" for v in row["ratios"])
        label = name.removeprefix("Qwen4")
        lines.append(
            f"| `{label}` | {short} | {ratios} | {row['ratio']:.3f} | {row['wins']}/4 |"
        )
    return "\n".join(lines)


def check_table(results, document):
    check(
        document.count(table(results)) == 1,
        "The timing table differs from the recorded runs",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    task = p.add_mutually_exclusive_group()
    task.add_argument("--capture", type=Path)
    task.add_argument(
        "--selectors", choices=PACKS, help="Print exact CLASS.NAME keys, one per line"
    )
    task.add_argument(
        "--table", action="store_true", help="Print the Markdown tables for the report"
    )
    task.add_argument(
        "--check-doc", action="store_true", help="Audit timing tables in hf-patches.md"
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--output", type=Path, default=REPORT)
    a = p.parse_args()
    if a.selectors or a.capture:
        first = release.read(release.REPORT)
        release.verify(first)
        specs = suites(first)
        if a.selectors:
            print(*specs[a.selectors].modes, sep="\n")
            return
        d = cli.gather(a.capture, specs, metadata())
        verify(d, a.git)
        a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    results = verify(release.read(a.output), a.git)
    if a.check_doc:
        check_table(results, Path(__file__).with_name("hf-patches.md").read_text())
        print("Checked 72 comparisons and the report tables")
    elif a.table:
        print(table(results))
    else:
        print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
