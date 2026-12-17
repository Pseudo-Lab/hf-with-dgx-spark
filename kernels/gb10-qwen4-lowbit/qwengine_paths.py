"""Audit 16 serial Qwen4 paths and plot useful throughput against BF16 agreement."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import answer_time
import evidence as ev
import micro_check as micro
import paired
import qwengine_check as qw
import sparkles_check as sparkles

NAMES = {
    "reference": "Transformers BF16",
    "attn-proj": "KREW 무손실",
    "ring-mid": "KREW W3",
    "parity-h16": "KREW W3 H16",
    "microscale": "KREW P4",
    "gguf-q4": "llama.cpp Q4",
    "gguf-head": "llama.cpp Q4 + MTP",
    "hibana-7": "Hibana NVFP4",
    "vllm-7": "vLLM NVFP4",
    "hibana-fast-12": "Hibana fast W3",
    "sparkles-base": "Sparkles 기본",
    "sparkles-mtp": "Sparkles MTP",
    "sparkles-df": "Sparkles DFlash2",
    "qwengine-base": "qwengine 기본",
    "qwengine-mtp": "qwengine MTP",
    "qwengine-df": "qwengine DFlash2",
}


def collect(folder, panel, git):
    """Retain a single timed run per path, including failed answers and EOS."""
    base, _ = sparkles.controls(panel)
    proven = sparkles.controls_with_time(base, panel, git)
    ref, original, prior = micro.controls(
        panel / "lowbit", panel / "holdout", panel / "parity-model", git
    )
    w, c, d = [
        ev.read(panel / "microscale" / (key + ".json"))
        for key in ("weights", "classic", "answers")
    ]
    micro.weights(w, ref, prior, git)
    micro.classic(c, w, ref, git)
    micro.answers(d, w, c, original, ref, git)
    proven["microscale"] = (d["results"], d["timed"])
    external = paired.load(panel, git=git)
    for tag, module, files in (
        ("sparkles", sparkles, panel / "sparkles"),
        ("qwengine", qw, folder),
    ):
        for method in module.MODES:
            record = ev.read(files / (method + ".json"))
            module.audit(record, method, panel, git=git)
            proven[tag + "-" + method] = (
                record["answers"]["results"],
                record["clocks"],
            )
    series = {
        k: (labels, [r["total_ns"] / 1e6 for r in clocks])
        for k, (labels, clocks) in proven.items()
    }
    for k in paired.PEERS:
        rows = external[k]["results"]
        series[k] = rows, [r["total_ms"] for r in rows]
    ev.check(series.keys() == NAMES.keys() and base == original, "Unexpected controls")
    return series


def compare(series):
    base, _ = series["reference"]
    rows = []
    for name in NAMES:
        labels, clocks = series[name]
        for task in answer_time.TASKS:
            rows.append(
                {
                    "path": name,
                    "task": task,
                    **answer_time.measure(base, labels, clocks, task),
                }
            )
    contrasts = []
    for tag in ("qwengine-base", "qwengine-mtp", "qwengine-df"):
        labels, times = series[tag]
        for peer in (
            "qwengine-base",
            "vllm-7",
            "hibana-7",
            "ring-mid",
            "sparkles-df",
            "hibana-fast-12",
            "attn-proj",
        ):
            if peer == tag:
                continue
            ref, baseline = series[peer]
            for task in answer_time.TASKS:
                ix = [
                    i for i, r in enumerate(ref) if task == "all" or r["task"] == task
                ]
                contrasts.append(
                    {
                        "reference": peer,
                        "candidate": tag,
                        "task": task,
                        "requests": len(ix),
                        **ev.transitions([ref[i] for i in ix], [labels[i] for i in ix]),
                        "same_ids": sum(
                            labels[i]["output_sha256"] == ref[i]["output_sha256"]
                            for i in ix
                        ),
                        "seconds_saved": sum(baseline[i] - times[i] for i in ix) / 1000,
                        "faster": sum(times[i] < baseline[i] for i in ix),
                        "tokens_saved": sum(
                            ref[i]["length"] - labels[i]["length"] for i in ix
                        ),
                    }
                )
    return rows, contrasts


def render(rows):
    data = [r for r in rows if r["task"] == "all"]
    ev.check(
        len(data) == len(NAMES) and all(v["questions"] == 450 for v in data),
        "Incorrect panel",
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 884" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10 한 대에서 Qwen 4 모델 16개 실행 조건 비교</title>',
        '<desc id="desc">오답과 첫 토큰 대기까지 포함한 분당 정답 수 순서다. 같은 입력에 대해 정답 수와 BF16 기준의 전체 생성 ID 일치 수를 함께 표시한다.</desc>',
        '<rect width="1140" height="884" fill="#f6fafb"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def rect(x, y, w, h, color, r=0):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    def label(x, y, s, *, size=16, bold=False, anchor="start", color="#142c3f"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    label(
        30,
        45,
        "Qwen 4   /   GB10 한 대에서 한 번에 한 요청씩 처리한 결과",
        size=26,
        bold=True,
    )
    label(
        30,
        82,
        "한국어 객관식 250회와 한국어·영어 수학 각 100회   ·   첫 토큰 대기와 오답 시간 포함",
        size=17,
        color="#425968",
    )
    label(30, 133, "실행 조건", bold=True)
    for x, title in (
        (724, "분당 정답"),
        (843, "정답 / 450"),
        (959, "총시간(초)"),
        (1106, "BF16과 같은 ID"),
    ):
        label(x, 133, title, bold=True, anchor="end")
    scale = max(110, 10 * (int(max(r["correct_per_minute"] for r in data) // 10) + 1))
    for i in range(0, scale, 25):
        x = 254 + i * 406 / scale
        label(f"{x:.2f}", 132, i, anchor="middle", size=14, color="#4c6473")
    for i, row in enumerate(sorted(data, key=lambda t: -t["correct_per_minute"])):
        name = row["path"]
        rate = row["correct_per_minute"]
        y = 169 + i * 40
        if name.startswith("qwengine-"):
            rect(18, y - 23, 1104, 38, "#e2f3ee", 4)
        elif i % 2 == 0:
            rect(18, y - 23, 1104, 38, "#ffffff", 4)
        color = (
            "#006652"
            if name.startswith("qwengine-")
            else "#214e88"
            if NAMES[name].startswith("KREW")
            else "#546d7c"
        )
        label(30, y + 5, NAMES[name], size=17, bold=True, color=color)
        rect(254, y - 13, 406, 16, "#e1e9ec", 3)
        rect(254, y - 13, rate * 406 / scale, 16, color, 3)
        label(724, y + 5, f"{rate:.2f}", anchor="end", bold=True, size=17, color=color)
        label(843, y + 5, row["correct"], anchor="end", size=17)
        label(959, y + 5, f"{row['wall_seconds']:,.1f}", anchor="end", size=17)
        label(
            1106,
            y + 5,
            row["matching_sequences"],
            anchor="end",
            bold=row["matching_sequences"] == 450,
            size=17,
        )
    rect(20, 801, 1100, 1, "#b9cbd4")
    label(
        30,
        833,
        "ID 일치는 전체 토큰열이 BF16과 같은 응답 수다. 로짓 또는 캐시 비트까지 확인한 응답 수와 구분한다.",
        size=16,
    )
    label(
        30,
        862,
        "모델 파일과 실행 경로에 따라 생성 길이가 달라진다. llama.cpp는 로컬 HTTP 시간을 포함한다.",
        size=15,
        color="#425968",
    )
    return "\n".join([*out, "</g></svg>", ""])


def report(folder, panel, git, write):
    series = collect(folder, panel, git)
    rows, contrasts = compare(series)
    for name, text in (
        ("paths.csv", sparkles.table(rows)),
        ("contrasts.csv", sparkles.table(contrasts)),
        ("paths.svg", render(rows)),
    ):
        path = folder / name
        if write:
            path.write_bytes(text.encode())
        ev.check(path.read_bytes() == text.encode(), "Stale " + name)
    print(len(NAMES), "serial paths with", len(contrasts), "paired comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=qw.OUT, nargs="?")
    p.add_argument("--panel", type=Path, default=qw.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report(a.folder, a.panel, a.git, a.write)
