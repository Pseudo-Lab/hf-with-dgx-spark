"""Render paired answer transitions for the 450 frozen requests, without a GPU."""

import argparse
import csv
import io
from html import escape
from math import ceil

import evidence as ev
import holdout
import paired

LABELS = {
    "lossless-plus": "KREW 무손실",
    "channel-3": "KREW channel-3",
    "compact-fast": "KREW compact-fast",
    "channel-4": "KREW channel-4",
    "coupled-4": "KREW coupled-4",
    "gguf-q4": "llama.cpp Q4",
    "gguf-head": "llama.cpp Q4 · MTP",
    "hibana-7": "Hibana NVFP4 · DFlash2",
    "vllm-7": "vLLM NVFP4 · DFlash2",
    "hibana-fast-12": "Hibana fast W3",
}
COUNTS = {"kmmlu": 250, "ko": 100, "en": 100}
FIELDS = ("same_output", "changed_both_right", "changed_both_wrong", "gained", "lost")


def totals(tests, flow):
    """Keep the paired bilingual endpoint separate from the 450 calls."""
    ev.check(
        tests["input_sha256"] == holdout.INPUT_SHA
        and tests["records"] == flow["sources"],
        "Different workloads",
    )
    ev.check(
        set(LABELS) == set(paired.ALL) - {"reference"}
        and set(COUNTS) == set(holdout.LIMITS),
        "Changed profiles or tasks",
    )

    def indexed(rows, field):
        by = {}
        for x in rows:
            if x["baseline"] != "reference" or x[field] == "both":
                continue
            key = (x["candidate"], x[field])
            ev.check(key not in by, "Repeated control")
            by[key] = x
        ev.check(
            set(by) == {(name, t) for name in LABELS for t in COUNTS},
            "Missing matched control",
        )
        return by

    changes = indexed(flow["transitions"], "task")
    contrasts = indexed(tests["contrasts"], "metric")
    summaries = {}
    base = {}
    for name in LABELS:
        stats = dict.fromkeys(FIELDS, 0)
        stats.update(reference_correct=0, correct=0)
        for task, n in COUNTS.items():
            x = changes[name, task]
            y = contrasts[name, task]
            ev.check(
                all(type(x[k]) is int and x[k] >= 0 for k in FIELDS)
                and x["n"] == y["n"] == n == sum(x[k] for k in FIELDS),
                "Broken transition count",
            )
            for k in ("gained", "lost"):
                ev.check(x[k] == y[k], "Conflicting change")
            a, b = y["old_correct"], y["new_correct"]
            ev.check(
                0 <= a <= n
                and 0 <= b <= n
                and a == base.setdefault(task, a)
                and a - x["lost"] + x["gained"] == b,
                "Unexpected correctness",
            )
            exact = a - x["lost"] - x["changed_both_right"]
            ev.check(0 <= exact <= x["same_output"], "Invalid unchanged answers")
            for k in FIELDS:
                stats[k] += x[k]
            stats["reference_correct"] += a
            stats["correct"] += b
        summaries[name] = stats
    ev.check(
        summaries["lossless-plus"]["same_output"] == 450, "Different lossless sequences"
    )
    return summaries


def table(data):
    buf = io.StringIO()
    columns = list(next(iter(data.values())))
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["profile", *columns])
    for key, row in data.items():
        writer.writerow([key, *(row[k] for k in columns)])
    return buf.getvalue()


def draw(data):
    ink = "#102D43"
    note = "#456579"
    plus = "#086457"
    minus = "#9B401E"
    head = "#E7EFF4"
    white = "#FCFEFF"
    width = 1160
    height = 262 + 51 * len(data)
    center = 695
    ref = next(iter(data.values()))["reference_correct"]
    axis = max(
        10, 10 * ceil(max(max(v["gained"], v["lost"]) for v in data.values()) / 10)
    )
    nodes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">원본과 비교해 정답이 바뀐 요청 수</title>',
        '<desc id="desc">각 행은 원본과 같은 450개 요청이다. 가운데 선의 왼쪽은 원본 정답을 놓친 수, 오른쪽은 새로 맞힌 수다.</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def rect(x, y, w, h, fill):
        nodes.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}"/>'
        )

    def txt(x, y, text, color=ink, sz=18, anchor="start", bold=False):
        nodes.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(text))}</text>'
        )

    rect(0, 0, width, height, white)
    rect(0, 0, 9, height, plus)
    txt(35, 45, "Qwen 4의 답이 바뀌면 정답 수도 달라질까?", sz=28, bold=True)
    txt(
        35,
        80,
        f"같은 입력 450개  ·  원본 정답 {ref}개  ·  한국어 객관식 250개와 수학 100문제의 한글·영문 쌍",
        note,
    )
    rect(25, 100, 1110, 56, head)
    txt(36, 134, "실행 경로", bold=True)
    for x, label, c in (
        (326, "ID 일치", ink),
        (443, "정오 유지", ink),
        (551, "놓침", minus),
        (840, "새로 맞힘", plus),
        (982, "정답 수", ink),
        (1085, "순변화", ink),
    ):
        txt(x, 134, label, c, 17, "middle", True)
    txt(center, 134, 0, note, 16, "middle")
    for i, (key, row) in enumerate(data.items()):
        y = 156 + 51 * i
        if i % 2:
            rect(25, y, 1110, 51, "#F2F6FA")
        rect(center, y, 1, 51, "#96AAB8")
        txt(36, y + 32, LABELS[key], sz=17, bold=not i)
        for x, v in (
            (326, row["same_output"]),
            (443, row["changed_both_right"] + row["changed_both_wrong"]),
            (982, row["correct"]),
        ):
            txt(x, y + 32, v, ink, 18, "middle", x == 982)
        for sign, count, c in ((-1, row["lost"], minus), (1, row["gained"], plus)):
            length = 109 * count / axis
            if count:
                rect(center - length if sign < 0 else center + 1, y + 18, length, 15, c)
            txt(center + sign * 144, y + 32, count, c, 18, "middle", True)
        diff = row["correct"] - ref
        txt(
            1085,
            y + 32,
            f"{diff:+d}" if diff else "0",
            plus if diff > 0 else minus if diff < 0 else note,
            18,
            "middle",
            True,
        )
    txt(
        36,
        height - 63,
        "ID 일치는 출력 토큰열 전체가 같은 요청이다. 정오 유지는 출력이 달라도 채점 결과가 같은 요청만 센다.",
        note,
        17,
    )
    txt(
        36,
        height - 33,
        f"막대 양쪽의 눈금은 각각 0~{axis}문항이다. 같은 수학 문제의 두 언어를 독립 표본으로 간주하지 않는다.",
        note,
        17,
    )
    nodes += ["</g>", "</svg>"]
    return "\n".join(nodes) + "\n"


def report(folder, *, write):
    data = totals(
        ev.read(folder / "paired.json"), ev.read(folder / "answer-effects.json")
    )
    for extension, contents in (("svg", draw(data)), ("csv", table(data))):
        dest = folder / ("answer-changes." + extension)
        if write:
            dest.write_text(contents)
        ev.check(dest.read_text() == contents, "Stale " + dest.name)
    print(len(data), "comparisons against Transformers on 450 requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    report(ev.OUT.parent, write=parser.parse_args().write)
