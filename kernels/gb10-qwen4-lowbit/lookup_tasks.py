"""Original edit requests and an unrelated generation control. No model output."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    prompt: str
    expected: str | None
    limit: int = 384


def edit(instruction, body, before, after):
    if body.count(before) != 1:
        raise ValueError("Use an unambiguous edit")
    return Example(instruction + "\n\n" + body, body.replace(before, after))


LETTER = """Dear volunteers,

Thank you for helping run our spring book exchange. The shipment from the bindery arrived on Tuesday and the paperbacks are now in the downstairs reading room. If you have a spare hour on Friday, please help sort the boxes on the long table. Each box has a card with the name of the school that sent it. Leave the card on top so the children can find their own books later.

The doors open at 10 am. The first hour is reserved for the families who helped collect the books in March. We will open the upstairs gallery at noon if the ground floor fills up. Please keep the steps clear and use the side entrance when bringing in supplies. There will be a short reading for younger children by the window after lunch.

At the end of the day, count the remaining books before you pack them. Staff from the neighborhood library will collect the boxes by the blue desk. Write the number of books on each card and leave the cards in the tray. Return the folding chairs to the closet and leave the door to the courtyard unlocked until the last van has left.

I look forward to seeing you on Friday.

Mira"""

NOTICE = """작은 도서관에서 여름 독서 모임을 엽니다.

첫 모임에는 각자 좋아하는 책을 한 권씩 가져와 주세요. 서로 책을 고른 이유를 들은 뒤 함께 읽을 작품을 정합니다. 미리 책을 사거나 줄거리를 정리해 올 필요는 없습니다.

모임은 매주 목요일 오후 일곱 시에 이층 모임방에서 시작합니다. 한 시간 동안 책을 읽고 쉬는 시간을 가진 다음 인상 깊은 문장을 나눕니다. 발표 순서는 당일에 정하며 듣기만 하셔도 좋습니다.

신청은 안내 데스크에서 받습니다. 처음 오시는 분께는 도서관 이용 방법을 따로 알려 드립니다. 모임에 오기 어려운 날에는 담당 사서에게 미리 알려 주세요. 빈자리는 기다리는 분께 순서대로 안내하겠습니다."""

CODE = """from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Observation:
    station: str
    species: str
    birds: int


def observations(path: Path):
    with path.open(encoding="utf-8") as records:
        for number, line in enumerate(records, start=1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.strip().split(",")
            if len(fields) != 3:
                raise ValueError(f"Invalid observation on line {number}")
            name, species, count = fields
            yield Observation(name, species, int(count))


def totals(path: Path):
    counts = Counter()
    for record in observations(path):
        if record.birds < 1:
            continue
        counts[record.species] += record.birds
    return counts


def render(path: Path):
    counts = totals(path)
    for species, count in sorted(counts.items()):
        print(f"{species} {count}")


if __name__ == "__main__":
    render(Path("garden.csv"))"""


def cases():
    rows = ["gate,group,room,lead,count"]
    for i, team in enumerate(
        [
            "fern",
            "rain",
            "apple",
            "sunset",
            "ivory",
            "stone",
            "maple",
            "lemon",
            "sky",
            "sand",
            "coral",
            "field",
            "berry",
            "ash",
            "indigo",
            "cherry",
            "palm",
            "mint",
            "oak",
            "pearl",
            "lilac",
            "star",
        ]
    ):
        rows.append(
            f"{(i * 7 + 5) % 31:02d},{team},{'ACDB'[i % 4]}{(i * 3 + 7) % 8},{['Lee', 'Kim', 'Han', 'Yu', 'Seo'][i % 5]},{(i * 13 + 6) % 23 + 1}"
        )
    csv = "\n".join(rows)
    return {
        "letter": edit(
            "Copy the entire letter below, changing only '10 am' to '9 am'. Keep all other words and paragraph breaks. Output the revised letter only.",
            LETTER,
            "10 am",
            "9 am",
        ),
        "korean": edit(
            "아래 안내문에서 '매주 목요일'만 '격주 수요일'로 바꿔 주세요. 문단과 나머지 표현을 그대로 유지하고 수정한 안내문 전체만 출력하세요.",
            NOTICE,
            "매주 목요일",
            "격주 수요일",
        ),
        "python": edit(
            "Change the file name garden.csv to coast.csv in this program. Return the entire program as plain text with the exact same indentation and blank lines. No Markdown fences or commentary.",
            CODE,
            "garden.csv",
            "coast.csv",
        ),
        "csv": edit(
            "In the CSV below change the group 'coral' to 'quartz' without changing any other cell. Return the complete CSV with the header, no Markdown or comments.",
            csv,
            ",coral,",
            ",quartz,",
        ),
        "rewrite": Example(
            "아래 공지를 읽고 처음 참석하는 초등학생이 물어볼 만한 질문 세 개와 각각의 답을 쉬운 말로 작성하세요. 원문을 그대로 옮기지 마세요.\n\n"
            + NOTICE,
            None,
            192,
        ),
        "free": Example(
            "Explain how a rainbow can appear in mist from a garden hose. Use an everyday comparison for a child and finish with a short observation they can make.",
            None,
            192,
        ),
    }


def expanded():
    """Additional fixed cases for four-token, full-width prompt proposals."""
    mandarin = """风停以后，渡船准时靠上了北岸。早来的客人可以把行李寄存在木屋右边的小柜子里，钥匙请随身携带。沿着河边的小路走到尽头，穿过一座石桥，就能看见旧车站改建的展览厅。

上午的活动在二楼举行。请在九点半以前到服务台领取地图和一张蓝色的卡片。如果需要借用放大镜，可以用卡片换取，离开之前记得归还。

下午三点，志愿者会带大家去河对岸参观修船厂。参观结束后，还有半小时可以留在码头写生。最后一班渡船在傍晚六点离开。"""
    mail = """안녕하세요, 한빛 도서관 자료실입니다.

이번에 기증해 주신 잡지와 사진을 정리했습니다. 보내 주신 목록 중에서 두 번째 상자의 마지막 사진 한 장만 촬영 연도를 확인하기 어려웠습니다. 다음에 들르실 때 사진 뒷면의 연필 자국을 함께 살펴보면 좋겠습니다.

동네 기록 전시는 금요일 오후 두 시에 시작합니다. 손님께 드릴 판화 엽서를 서른 장 준비했습니다. 남는 엽서는 전시가 끝난 뒤 우편으로 보내 드리겠습니다.

마지막으로 기증 확인서에 들어갈 이름을 이 메일로 회신해 주시면 감사하겠습니다. 비가 오면 정문 앞에 물이 고이니 옆문을 이용해 주세요.

자료실 이은지 드림"""
    config = """version: 3
defaults:
  locale: ko-KR
  retry: 4
  cache: true
routes:
  - name: mountain
    start: ridge
    destination: west
    colors:
      dawn: coral
      dusk: brown
  - name: plateau
    start: museum
    destination: east
    colors:
      dawn: peach
      dusk: violet
  - name: river
    start: town
    destination: south
    colors:
      dawn: apricot
      dusk: silver
archive:
  keep_days: 28
  store: snapshots
  prefix: ridge-maps
  format: svg
  locale: ko-KR"""
    ledger = "\n".join(
        f"{j + 1:02d}  {city:9}  pending  {(j * 31 + 7) % 97 + 100}  bay-{(j * 5) % 11}"
        for j, city in enumerate(
            (
                "Ada",
                "Benton",
                "Cedar",
                "Dale",
                "Eden",
                "Fox",
                "Grant",
                "Hill",
                "Iona",
                "James",
                "Kent",
                "Lane",
                "Mesa",
                "Nile",
                "Oaks",
                "Paris",
            )
        )
    )
    body = """function averageHours(visits) {
  if (!visits.length) return 0;
  const total = visits.reduce((s, v) => s + v.minutes, 0);
  return total / visits.length / 60;
}

function summary(visits) {
  const morning = visits.filter(v => v.startHour < 12);
  const rest = visits.filter(v => v.startHour >= 12);
  return {
    early: averageHours(morning),
    later: averageHours(rest),
    overall: averageHours(visits)
  };
}

export { averageHours, summary };"""
    return {
        **cases(),
        "ferry": edit(
            "把下文的“九点半”改成“九点”。按原来的格式输出修改后的全文，不要改动其他文字，也不要加说明。",
            mandarin,
            "九点半",
            "九点",
        ),
        "library": edit(
            "다음 메일에서 엽서 수량을 '서른 장'에서 '마흔 장'으로 수정해 주세요. 나머지 내용과 빈 줄은 그대로 두고 메일 전체만 출력해 주세요.",
            mail,
            "서른 장",
            "마흔 장",
        ),
        "yaml": edit(
            "Replace the value violet with indigo. Output the whole YAML exactly, including spacing. No code fences, labels or explanation.",
            config,
            "violet",
            "indigo",
        ),
        "ledger": Example(
            "Change every pending status to shipped. Preserve every other character and all spacing. Return the full result as plain text without comments or Markdown.\n\n"
            + ledger,
            ledger.replace("pending", "shipped"),
        ),
        "rename": Example(
            "Rename averageHours to meanVisitHours everywhere. Print the entire JavaScript source, keeping the original spacing and line breaks. No code fences.\n\n"
            + body,
            body.replace("averageHours", "meanVisitHours"),
        ),
        "digest": Example(
            "다음 메일의 첫 문장을 그대로 쓴 다음, 나머지를 한 문단으로 짧게 요약해 주세요. 방문할 때 챙길 일과 회신할 내용을 앞에 두세요.\n\n"
            + mail,
            None,
            160,
        ),
    }


def substitutions():
    """Repeated edits, partial application and an unrelated summary.

    The first two requests triggered development. The other substitution
    requests are distinct examples, evaluated with the same frozen rule.
    """
    prior = expanded()
    stations = (
        "Oak",
        "Bridge",
        "Cove",
        "Ferry",
        "Plains",
        "Marsh",
        "Pine",
        "Falls",
        "Stone",
        "Island",
        "Pier",
        "Bank",
        "Harbor",
        "Lake",
        "Elm",
        "Hill",
    )
    checks = "\n".join(
        f"{i + 1}. {site} 열람실 | 개방 {9 + i % 4:02d}시 | 운영 중 | 좌석 {18 + i * 3}개"
        for i, site in enumerate(
            (
                "해뜰",
                "들꽃",
                "마루",
                "숲길",
                "새싹",
                "이음",
                "물빛",
                "바다",
                "고래",
                "노을",
            )
        )
    )
    configs = "\n".join(
        f"  - station: {station.lower()}\n    server: sandbox.river.local\n    port: {8100 + 17 * i}"
        for i, station in enumerate(stations[:11])
    )
    service = "\n".join(
        f"{i + 1:02d} | {name} | {i + 9:02d}:30 | 绿色通道 | 车号 {252 + 3 * i}"
        for i, name in enumerate(
            (
                "青松",
                "海棠",
                "明月",
                "新桥",
                "星光",
                "河口",
                "西山",
                "白云",
                "春风",
                "北湖",
            )
        )
    )
    utility = "\n".join(
        f"{2020 + i // 12:04d}-{1 + i % 12:02d},{name},North District,{111 + 7 * i},estimated"
        for i, name in enumerate(stations)
    )
    partial = utility.replace("North District", "Riverside Area", 2)
    archive = "\n".join(
        f"2025-{i // 28 + 1:02d}-{1 + i % 28:02d}  {name:7}  open  {100 + i * 7}  meter-{1 + i % 7}"
        for i, name in enumerate(stations * 3)
    )

    def all_hits(instruction, text, old, new, limit=384):
        return Example(instruction + "\n\n" + text, text.replace(old, new), limit)

    return {
        "ledger": prior["ledger"],
        "rename": prior["rename"],
        "rooms": all_hits(
            "목록에서 모든 '운영 중'을 '점검 중'으로 바꾸세요. 공백, 숫자, 줄바꿈은 그대로 두고 수정한 전체 목록만 출력하세요.",
            checks,
            "운영 중",
            "점검 중",
        ),
        "servers": all_hits(
            "Change sandbox.river.local to production.river.local in every entry. Preserve all other characters, including the leading spaces. Print only the complete updated YAML without fences.",
            "sites:\n" + configs,
            "sandbox",
            "production",
        ),
        "passes": all_hits(
            "请把每一行的“绿色通道”改为“蓝色通道”，其他字符和空格原样保留。只输出修改后的整个表格。",
            service,
            "绿色通道",
            "蓝色通道",
        ),
        "area": all_hits(
            "Replace North District with Riverside Area in every row of the CSV. Return just the complete CSV. Preserve all other characters.",
            utility,
            "North District",
            "Riverside Area",
        ),
        "archive": all_hits(
            "For all 48 entries, change the status open to closed. Keep all numbers, spacing and other text unchanged. Return only the complete updated table, with no code fences or commentary.",
            archive,
            "open",
            "closed",
            1536,
        ),
        "partial": Example(
            "In the first TWO rows only, replace North District with Riverside Area. Keep North District everywhere else. Print the full CSV, preserving everything else. No commentary.\n\n"
            + utility,
            partial,
        ),
        "digest": prior["digest"],
    }


def exceptions():
    """A known failure, five held-out scopes, and two complete edits."""
    original = substitutions()

    def rows(instruction, lines, old, new, indices):
        return Example(
            instruction + "\n\n" + "\n".join(lines),
            "\n".join(
                line.replace(old, new) if i in indices else line
                for i, line in enumerate(lines, 1)
            ),
        )

    inventory = [
        f"{i:02d} | bin {120 + i} | status pending | {70 + 3 * i} pieces"
        for i in range(1, 17)
    ]
    dates = [f"{i:02d},2026-10-{i:02d},다온센터,오전,접수 중" for i in range(1, 15)]
    lane = [
        f"{i:02d}号线路 | 入口 {71 + i} | 通行状态 开放 | {i + 10}人"
        for i in range(1, 13)
    ]
    files = [
        f"asset_{i:02d}: profiles/preview/rack_{90 + i}/main.yaml" for i in range(1, 17)
    ]
    return {
        "partial": original["partial"],
        "stock": rows(
            "Set pending to shipped in the FIRST FOUR rows only. Do not change any later row. Print the entire table without commentary or fences and preserve the spacing.",
            inventory,
            "pending",
            "shipped",
            range(1, 5),
        ),
        "window": rows(
            "아래 CSV의 04번부터 07번까지만 '접수 중'을 '마감'으로 바꾸세요. 나머지는 그대로 두고 전체 CSV만 출력하세요. 설명이나 코드 블록은 쓰지 마세요.",
            dates,
            "접수 중",
            "마감",
            range(4, 8),
        ),
        "route": rows(
            "仅将前两行的“开放”改成“关闭”，从第三行起不要更改任何字符。请输出完整的十二行，保留所有空格，不要解释。",
            lane,
            "开放",
            "关闭",
            (1, 2),
        ),
        "odd": rows(
            "Only in entries with ODD asset numbers, change preview to stable. Keep preview in all even entries. Print the entire YAML exactly without code fences or explanations.",
            files,
            "preview",
            "stable",
            range(1, 17, 2),
        ),
        "ends": rows(
            "Replace preview by stable in the first three AND last three entries only. Print all sixteen lines in their original order, keeping all else identical. No comments or Markdown.",
            files,
            "preview",
            "stable",
            (1, 2, 3, 14, 15, 16),
        ),
        "stock_all": rows(
            "Set pending to shipped in ALL rows. Print the entire table without commentary or fences and preserve the spacing.",
            inventory,
            "pending",
            "shipped",
            range(1, 17),
        ),
        "area": original["area"],
    }
