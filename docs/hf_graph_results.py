"""Rebuild the nine HF CLI timing tables without network or device dependencies."""

import argparse
import json
from statistics import fmean, median

from check_hf_focus import RUNS
from hf_cli_suite import ROOT, check

BASE = ROOT / "reports/qwen4-gb10"
SOURCES = BASE / "gb10-01"
REPORT = BASE / "hf-graphs.md"
FIRST = "<!-- hf:graphs -->"
LAST = "<!-- /hf:graphs -->"
# A missing left selector uses the matching reference in that same row.
PAIRS = (
    (
        "window-commit",
        "Qwen4WindowCommit",
        ["bf16_c4", "bf16_c8", "w3_c4", "w3_c8"],
        "{}",
        "{}_buffered",
    ),
    (
        "prompt-mixer",
        "Qwen4PromptMixer",
        [
            "p514",
            "p514_last",
            "p2132",
            "p2132_last",
            "p8241",
            "p8241_last",
            "p17475",
            "p17475_last",
        ],
        None,
        "{}",
    ),
    ("delta-decay", "Qwen4DeltaDecay", [514, 2132, 8241, 17475, 32768], None, "p{}"),
    (
        "paired-qsa",
        "Qwen4PairedQSA",
        [128, 1024, 2049, 4111, 6144, 8192, 16422, 32768],
        "single{}",
        "pair{}",
    ),
    (
        "linked-bf16",
        "Qwen4LinkedBF16",
        ["joint", "query", "out", "vocab"],
        "{}_split",
        "{}_linked",
    ),
    (
        "shared-expert",
        "Qwen4SharedExpert",
        ["gate32", "gate64", "gate128", "down32", "down64", "down128"],
        "{}_split",
        "{}_linked",
    ),
    (
        "leaf-delta",
        "Qwen4LeafDelta",
        [12, 22, 32, 42, 52, 62, 17, 44],
        "split{}",
        "fork{}",
    ),
    (
        "narrow-int8",
        "Qwen4NarrowINT8",
        [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
            "joint8",
            "query1",
            "query2",
            "query3",
            "query4",
            "query5",
            "query6",
            "query7",
            "query8",
            "output1",
            "output2",
            "output3",
            "output4",
            "output5",
            "output6",
            "output7",
            "output8",
        ],
        "{}_original",
        "{}_narrow",
    ),
    (
        "ple-panel",
        "Qwen4PLEPanel",
        ["ple32", "ple64", "ple128", "ple256", "ple512"],
        "{}_split",
        "{}_linked",
    ),
)


def table(data, family, keys, before, after):
    groups = []
    for run in RUNS:
        (rows,) = data["rows"][run].values()
        index = {r["workload"]: r for r in rows}
        wanted = {t.format(k) for t in (before, after) if t for k in keys}
        check(len(index) == len(rows) and set(index) == wanted, "Incomplete workloads")
        for r in rows:
            check(
                r["verified"] is True
                and r["timing_mode"] == "cuda_graph"
                and r["benchmark"] == family
                and r["iterations"] == 25
                and r["warmup"] == 5,
                "Invalid execution",
            )
        groups.append(index)

    def times(row, name="device"):
        samples = row[name + "_samples_ms"]
        check(len(samples) == 25 and min(samples) > 0, "Bad CUDA timings")
        return fmean(samples), median(samples)

    parts = []
    for k in keys:
        right = after.format(k)
        base = []
        case = []
        for pair in groups:
            row = pair[right]
            if before:
                prior = pair[before.format(k)]
                check(
                    prior["params"]["input_sha256"] == row["params"]["input_sha256"],
                    "Different inputs",
                )
                base.append(times(prior))
            else:
                base.append(times(row, "ref_device"))
            case.append(times(row))
        am, ap = map(median, zip(*base, strict=True))
        bm, bp = map(median, zip(*case, strict=True))
        wins = sum(b[0] < a[0] for a, b in zip(base, case, strict=True))
        parts.append((k, am, bm, am / bm, wins, ap / bp))
    return parts


def render(folder=SOURCES):
    out = [FIRST, ""]
    for key, family, keys, left, right in PAIRS:
        filename = "hf-" + key + ".json"
        data = json.loads((folder / filename).read_text())
        rows = table(data, family, keys, left, right)
        tag = "A / B" if left else "기준 / B"
        title = "A와 B" if left else "기준 함수와 B"
        desc = f"`{left}`, `{right}`" if left else f"같은 행의 기준 함수, `{right}`"
        out.extend(
            [
                f"### {family}",
                "",
                f"[네 차례의 표본](gb10-01/{filename}) · [검사기](../../docs/check_hf_{key.replace('-', '_')}.py) · {title}는 각각 {desc} 순서다. `{{}}`에 첫 열을 넣는다.",
                "",
                f"| 조건 | {'A' if left else '기준'}(ms) | B(ms) | {tag} | B 우세 | 중앙값 비율 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, a, b, ratio, wins, alternate in rows:
            out.append(
                f"| `{label}` | {a:.5f} | {b:.5f} | {ratio:.3f}× | {wins}/4 | {alternate:.3f}× |"
            )
        out.append("")
    out.append(LAST)
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    text = REPORT.read_text()
    check(
        text.count(FIRST) == text.count(LAST) == 1
        and text.index(FIRST) < text.index(LAST),
        "Missing timing section",
    )
    start = text.index(FIRST)
    end = text.index(LAST) + len(LAST)
    expected = render()
    if a.write:
        REPORT.write_text(text[:start] + expected + text[end:])
    else:
        check(text[start:end] == expected, "Stale HF Graph tables")
    print(len(PAIRS), "groups", sum(len(p[2]) for p in PAIRS), "comparisons")


if __name__ == "__main__":
    main()
