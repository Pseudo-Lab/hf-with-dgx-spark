"""Generate the single-Spark comparison and the local interactive receipt explorer."""

import argparse
import json
from html import escape
from pathlib import Path

import spark_receipts as s


def label(row):
    return row["id"].removeprefix("qwen4-35b-").removeprefix("a3b-")


def main_rows(d):
    return sorted(
        (x for x in d["runs"] if s.primary(x)),
        key=lambda x: -x["concurrency"]["8"]["rate"],
    )


def svg(d):
    width = 1170
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="860" viewBox="0 0 1170 860" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4-35B-A3B 코드 요청을 한 대에서 동시에 처리한 속도</title>',
        '<desc id="desc">각 패키지에서 대표 기록 하나를 골랐다. 동시 요청 8개에서 첫 토큰과 스케줄링을 포함한 처리량 순이다. 선은 세 번의 범위다.</desc>',
        '<rect width="1170" height="860" fill="#f8fafc"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]
    dark = "#162a46"
    gray = "#43566d"
    teal = "#047369"
    orange = "#b5501e"

    def text(x, y, b, size=15, color=dark, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(b))}</text>'
        )

    def line(x, x1, y, y1, c, w=1):
        out.append(
            f'<line x1="{x}" x2="{x1}" y1="{y}" y2="{y1}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    def dot(x, y, c, r):
        out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    text(34, 39, "Qwen4-35B-A3B    /    DGX Spark 1대    /    코드 작성", 16, teal, 700)
    text(34, 82, "동시 요청 수에 따른 전체 처리량", 31, dark, 700)
    text(34, 117, "세 번의 중앙값  ·  요청당 256토큰  ·  첫 토큰 대기 포함", 16, gray)
    dot(622, 111, orange, 5)
    text(638, 117, "1개", 15)
    line(710, 764, 111, 111, teal, 3)
    dot(737, 111, teal, 6)
    text(778, 117, "8개 및 최솟값~최댓값", 15)
    text(1129, 117, "토큰/초", 15, gray, 500, "end")
    text(34, 165, "공개 실행 ID", 15, gray, 600)
    x0 = 334
    for t in (0, 100, 200, 300, 400, 500):
        text(x0 + t, 165, t, 14, gray, 400, "middle")
    for x, a in [(899, "1개"), (980, "8개"), (1053, "과제"), (1133, "짧은 NLL")]:
        text(x, 165, a, 15, gray, 600, "end")
    for i in range(16):
        if i % 2 == 0:
            out.append(
                f'<rect x="26" y="{180 + i * 37}" width="{width - 52}" height="37" fill="#ecf1f5"/>'
            )
    for t in range(0, 501, 100):
        line(x0 + t, x0 + t, 177, 769, "#d0dce4")
    for i, r in enumerate(main_rows(d)):
        y = 199 + i * 37
        a, b = (r["concurrency"][tag] for tag in ("1", "8"))
        text(34, y + 5, label(r), 14, dark, 600)

        def xx(z):
            s.check(0 < z < 530, "Outside axis")
            return round(x0 + z, 2)

        line(xx(a["rate"]), xx(b["rate"]), y, y, "#b5c8d3", 1.5)
        dot(xx(a["rate"]), y, orange, 4.5)
        l, u = xx(min(b["rates"])), xx(max(b["rates"]))
        line(l, u, y, y, teal, 2)
        for at in (l, u):
            line(at, at, y - 4, y + 4, teal, 1.5)
        dot(xx(b["rate"]), y, teal, 5.5)
        text(899, y + 5, f"{a['rate']:.1f}", 15, orange, 600, "end")
        text(980, y + 5, f"{b['rate']:.1f}", 15, teal, 700, "end")
        text(1053, y + 5, f"{len(r['passed'])}/12", 14, dark, 500, "end")
        nll = r["nll"]["short"]
        text(
            1133, y + 5, f"{nll:.4f}" if nll is not None else "—", 14, gray, 500, "end"
        )
    text(
        34,
        806,
        "SparkModelBench  ·  839c1393  ·  같은 비교 ID와 세부 시간이 있는 패키지 대표 기록 16건  ·  출력 검사 15개 통과",
        15,
        gray,
    )
    text(
        34,
        834,
        "과제는 별도로 평가한 12개 중 통과한 수다. 짧은 문서 46개의 평균 음의 로그 확률(NLL)은 낮을수록 좋다.",
        15,
        gray,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def table(d):
    out = [
        "| 공개 실행 ID | 대상 / KV | 1개 | 2개 | 4개 | 8개 | 8개 범위 | 첫 토큰 초 | 과제 | 짧은 NLL | 긴 NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in main_rows(d):
        rates = x["concurrency"]
        c = rates["8"]
        lo, hi = min(c["rates"]), max(c["rates"])
        link = f"[{label(x)}]({s.URL}/leaderboard/runs/{x['id']})"
        nll = [x["nll"][k] for k in ("short", "long_32k")]
        cols = [
            link,
            x["target"] + " / " + x["kv"],
            *[f"{rates[j]['rate']:.2f}" for j in s.N],
            f"{lo:.2f}~{hi:.2f}",
            f"{c['ttft']:.3f}",
            str(len(x["passed"])) + "/12",
            *[f"{v:.4f}" if v is not None else "—" for v in nll],
        ]
        out.append("| " + " | ".join(cols) + " |")
    return "\n".join(out) + "\n"


def html(d):
    data = []
    for row in d["runs"]:
        data.append(
            {
                "primary": s.primary(row),
                "label": label(row),
                "id": row["id"],
                "package": row["package"],
                "vendor": row["vendor"],
                "date": row["date"],
                "tp": row["tp"],
                "selected": row["selected"],
                "target": row["target"],
                "kv": row["kv"],
                "tasks": len(row["passed"]),
                "gates": s.gates(row),
                "comparison": row["comparison"],
                "source": row["source"],
                "code": row["decode"]["code"]["rate"],
                "short": row["nll"]["short"],
                "long": row["nll"]["long_32k"],
                "c": {
                    j: {
                        k: v
                        for k, v in values.items()
                        if k in ("ttft", "rate", "rates")
                    }
                    for j, values in row["concurrency"].items()
                },
            }
        )
    raw = json.dumps(
        data, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("spark_panel.html").read_text()
    s.check(
        template.count("@URL@") == template.count("@DATA@") == 1, "Invalid template"
    )
    return template.replace("@URL@", s.URL).replace("@DATA@", raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--folder", default=s.DEST, type=Path)
    p.add_argument("--report", default=s.DEST.parents[1] / "spark-panel.md", type=Path)
    a = p.parse_args()
    d = s.frozen(a.folder)
    files = {a.folder / "speed.svg": svg(d), a.folder / "explore.html": html(d)}
    for path, expected in files.items():
        if a.write:
            path.write_text(expected)
        s.check(path.read_text() == expected, f"Stale {path.name}")
    start = "<!-- public-spark-start -->\n"
    end = "<!-- public-spark-end -->"
    text = a.report.read_text()
    s.check(text.count(start) == text.count(end) == 1, "Missing comparison table")
    before, tail = text.split(start)
    old, after = tail.split(end)
    new = table(d)
    if a.write:
        a.report.write_text(before + start + new + end + after)
    else:
        s.check(old == new, "Stale comparison table")
    print(
        "Checked",
        len(main_rows(d)),
        "primary rows and",
        len(d["runs"]),
        "public submissions",
    )


if __name__ == "__main__":
    main()
