"""Sum two measured kernel profiles without averaging percentages or tokens/s."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import evidence as ev
import expert_cost_check as base


def rollup(rows):
    cells = {}
    for row in rows:
        if row["phase"] != "decode":
            continue
        key = (row["profile"], row["case"])
        item = cells.setdefault(
            key,
            {
                "kernels_ns": int(row["total_ns"]),
                "calls": int(row["total_calls"]),
                "steps": int(row["target_steps"]),
                "groups": Counter(),
                "seen": set(),
                "seen_calls": 0,
            },
        )
        ev.check(
            item["kernels_ns"] == int(row["total_ns"])
            and item["calls"] == int(row["total_calls"])
            and item["steps"] == int(row["target_steps"]),
            "Inconsistent kernel totals",
        )
        item["seen_calls"] += int(row["calls"])
        name = row["family"]
        ev.check(name not in item["seen"], "Duplicate family")
        item["seen"].add(name)
        if name in ("mixed_up", "p4_up", "w3_up"):
            group = "up"
        elif name in ("mixed_down", "p4_down", "w3_down"):
            group = "down"
        elif name in ("joint", "attention_linear"):
            group = "attn"
        elif name in ("_hcproj", "head"):
            group = name
        else:
            group = "rest"
        item["groups"][group] += int(row["ns"])
    ev.check(
        set(cells) == {(p, c) for p in base.PROFILES for c in ("short", "code")},
        "Coverage changed",
    )
    result = {}
    for profile in base.PROFILES:
        items = [cells[profile, k] for k in ("short", "code")]
        steps = sum(i["steps"] for i in items)
        groups = Counter()
        for i in items:
            ev.check(
                i["seen_calls"] == i["calls"]
                and i["groups"].total() == i["kernels_ns"],
                "Missing events",
            )
            groups.update(i["groups"])
        ev.check(steps > 0 and len(groups) == 6, "No samples")
        result[profile] = {
            "groups_ns": dict(groups),
            "kernels_ns": groups.total(),
            "calls": sum(i["calls"] for i in items),
            "steps": steps,
            "steps_by_input": [i["steps"] for i in items],
            "total_by_input_ns": [i["kernels_ns"] for i in items],
        }
    return result


def diagram(result):
    # Width is time on both axes, with the unit and denominator explicit.
    title = "GB10에서 확인한 Qwen 4 검증 비용"
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="619" viewBox="0 0 1024 619" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        '<desc id="d">49토큰과 847토큰 입력에서 각각 첫 토큰 뒤에 127개를 생성했다. 검증당 CUDA 커널 시간은 22~23밀리초이고 두 요청의 검증 횟수는 89, 94, 106회로 갈린다.</desc>',
        '<rect width="1024" height="619" fill="#fcfdfd"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif" fill="#122c37">',
    ]

    def text(x, y, txt, size=16, w=500, align="start", ink="#142f3c"):
        s.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{w}" text-anchor="{align}" fill="{ink}">{txt}</text>'
        )

    def bar(x, y, width, height, color):
        s.append(
            f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="{height}" fill="{color}"/>'
        )

    text(32, 46, title, 27, 700)
    text(990, 45, "CUDA Rust  /  MTP7  /  배치 1", 15, 600, "end", "#28626c")
    text(
        32,
        80,
        "두 입력에서 각각 127개를 더 생성할 때의 커널 시간 합계다. 첫 토큰과 복사 및 대기 시간은 제외했다.",
        16,
    )
    palette = ["#1c4971", "#227771", "#e8ad41", "#ccdce1"]
    for x, label, c in zip(
        (36, 218, 439, 676),
        ("전문가 투영", "어텐션 입출력 투영", "잔차 투영과 출력층", "나머지 커널"),
        palette,
        strict=True,
    ):
        bar(x, 106, 16, 16, c)
        text(x + 24, 120, label, 15)
    names = {"channel4": "Channel4", "expert4": "expert4", "expert35": "expert35"}
    for top, heading, unit, scale, desc in [
        (171, "검증 한 번당 평균", "ms", 30, "전문가와 어텐션 입출력이 전체의 약 절반"),
        (394, "두 요청의 합계", "초", 290, "검증 횟수는 두 입력 길이의 순서대로 표기"),
    ]:
        text(32, top, heading, 21, 700)
        text(990, top, desc, 15, 400, "end", "#44606a")
        for i, (key, name) in enumerate(names.items()):
            r = result[key]
            ys = top + 22 + i * 54
            text(32, ys + 25, name, 17, 600)
            a, b = r["steps_by_input"]
            text(
                185,
                ys + 25,
                f"{a}+{b}회" if unit == "초" else f"{r['steps']}회",
                14,
                500,
                "end",
                "#47626c",
            )
            x = 207
            g = r["groups_ns"]
            divisor = 1e6 * r["steps"] if unit == "ms" else 1e9
            groups = (
                g["up"] + g["down"],
                g["attn"],
                g["_hcproj"] + g["head"],
                g["rest"],
            )
            for j, (v, color) in enumerate(zip(groups, palette, strict=True)):
                width = scale * v / divisor
                bar(x, ys, width, 39, color)
                text(
                    x + width / 2,
                    ys + 25,
                    f"{v / divisor:.2f}",
                    15,
                    600,
                    "middle",
                    "white" if j < 2 else "#122c37",
                )
                x += width
            text(
                990, ys + 25, f"{r['kernels_ns'] / divisor:.2f} {unit}", 17, 700, "end"
            )
        if unit == "ms":
            bar(32, top + 194, 958, 1, "#ccdade")
    text(
        32,
        598,
        "입력 49토큰과 847토큰  ·  같은 양자화 형식에서만 로짓과 캐시를 대조했다. 반올림으로 합계가 다를 수 있다.",
        14,
        400,
        "start",
        "#45636e",
    )
    return "\n".join(s + ["</g></svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=base.OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    with (a.folder / "summary.csv").open(newline="", encoding="utf-8") as f:
        result = rollup(csv.DictReader(f))
    for k, r in result.items():
        n = r["steps"]
        print(
            k,
            n,
            round(r["kernels_ns"] / n / 1e6, 3),
            {name: round(t / n / 1e6, 3) for name, t in r["groups_ns"].items()},
        )
    raw = json.dumps(result, sort_keys=True, indent=2) + "\n"
    path = a.folder / "steps.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Changed timing rollup")

    chart = a.folder / "steps.svg"
    svg = diagram(result)
    if a.write:
        chart.write_text(svg, encoding="utf-8")
    ev.check(chart.read_text(encoding="utf-8") == svg, "Changed timing plot")


if __name__ == "__main__":
    main()
