"""KMMLU changes by pre-existing score separation, with exact denominators."""

from html import escape

import evidence as ev


def render(rows, title, labels):
    ev.check(
        len(rows) == 7
        and rows[-1]["margin"] == "all"
        and rows[-1]["questions"] == sum(r["questions"] for r in rows[:-1]) == 250,
        "Need the six score ranges and total",
    )
    ink, muted = "#102D42", "#4A6275"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="602" viewBox="0 0 1160 602" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        '<desc id="desc">상위 두 선택지의 기존 로짓 차이에 따라 네 선택지 중 1위, 생성 토큰열, 생성 답안의 추출 결과가 달라진 문항의 비율을 표시한다. 가로 막대는 모두 0부터 100퍼센트다.</desc>',
        '<rect width="1160" height="602" fill="#ffffff"/>',
        '<g font-family="Noto Sans CJK KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif">',
    ]

    def text(x, y, s, size=16, c=ink, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(s))}</text>'
        )

    def rect(x, y, width, height, fill, r=0):
        out.append(
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" fill="{fill}" rx="{r}"/>'
        )

    text(32, 45, title, 27, ink, 700)
    text(1128, 43, "Qwen4-35B-A3B    /    KMMLU 250", 15, muted, 600, "end")
    text(
        32,
        82,
        labels
        + "   ·   기존 1·2위 로짓 차이로 문항을 나눴다. 각 막대는 0~100%로 같은 눈금을 쓴다.",
        17,
        muted,
    )
    rect(25, 107, 1110, 43, "#EAF1F5", 6)
    text(40, 135, "로짓 차이", 16, ink, 600)
    text(237, 135, "문항 수", 16, ink, 600, "end")
    columns = (
        (276, "choice_changed", "네 선택지 중 1위 변경", "#235990"),
        (565, "sequence_changed", "생성 토큰열 변경", "#93521D"),
        (854, "answer_changed", "추출한 답 변경", "#007362"),
    )
    for x, _, name, col in columns:
        text(x, 135, name, 16, col, 700)
    bins = (
        "동점",
        "0 초과 ~ 0.5",
        "0.5 초과 ~ 1",
        "1 초과 ~ 2",
        "2 초과 ~ 4",
        "4 초과",
        "전체",
    )
    for i, (name, row) in enumerate(zip(bins, rows, strict=True)):
        y = 184 + 51 * i
        n = row["questions"]
        if i == 6:
            rect(25, y - 30, 1110, 48, "#F0F5F7", 5)
        text(40, y, name, 16, ink, 700 if i == 6 else 500)
        text(237, y, n, 17, ink, 600, "end")
        for x, key, _, col in columns:
            count = row[key]
            ev.check(0 <= count <= n, "Invalid count")
            rect(x, y - 13, 135, 13, "#DFE8ED", 3)
            if count:
                rect(x, y - 13, 135 * count / n, 13, col, 3)
            label = f"{count}  ({100 * count / n:.1f}%)" if n else "—"
            text(x + 256, y, label, 15, col, 600, "end")
    rect(32, 525, 1096, 1, "#C9D9DF")
    text(
        32,
        554,
        "괄호 안은 각 구간에서 달라진 문항의 비율이다. 세 지표는 같은 문항에서 겹칠 수 있다.",
        15,
        muted,
    )
    text(
        32,
        580,
        "생성은 최대 32토큰까지 이어 갔다. 추출한 답은 A·B·C·D 또는 판독 불가 중 하나다.",
        15,
        muted,
    )
    out.extend(("</g>", "</svg>"))
    return "\n".join(out) + "\n"
