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
        ["fern", "rain", "apple", "sunset", "ivory", "stone", "maple", "lemon", "sky", "sand", "coral", "field", "berry", "ash", "indigo", "cherry", "palm", "mint", "oak", "pearl", "lilac", "star"]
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
