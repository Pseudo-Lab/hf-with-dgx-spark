"""Identical, real project handoffs. The files came from the first BF16 run."""

import tasks

INPUTS = {
    "bench": [
        "7aa9ee91b3026c229dcc539388a1fc64017b61f70c88cfe2005a61c5e3105825",
        "898808b1a7a59fab93889d124aa754c6cbb7f78ebfbbbacd6520950918b707a3",
    ],
    "trip": [
        "3083c08e7010dad55e218855f442d37ec16a49cce2857404ac587cd8d6e52ae4",
        "f9f1acb7b32f14d2cb3f705176af2d5ff05a0fb68d45fdf0ca491708b37e800e",
    ],
    "stock": [
        "be27c08dbee3866bb76860b86942533df9cdca0d02aa84b774bdee693d4d57cb",
        "e9bbe62ef97ee7ba6e6c1cd7a1b097d823bf032c37c0659805aa48b990cf149e",
    ],
}
SPEC = {
    "bench": """휴대폰에서 기준 실험을 고르려고 보니 삭제 버튼이 화면 오른쪽에 숨어 있습니다. 390px에서도 표나 영역 안을 좌우로 밀지 않고 각 행의 삭제 버튼 전체를 볼 수 있게 해 주세요. 6.9 토큰처럼 소수로 입력하면 저장하지 마세요. 기존 실험이나 기준 선택도 유지해야 합니다.""",
    "trip": """사용자가 78.6원을 입력했는데 78원으로 그냥 저장됐습니다. 원 단위 정수만 저장해 주세요. 이전 버전에서 저장한 내역이 새 버전을 열었을 때 사라졌습니다. 참여 정보가 없는 옛 지출은 세 명 모두가 참여한 것으로 처리하고, 각 지출별로 나머지를 배분해 잔액을 다시 계산하세요.""",
    "stock": """현재 3개, 목표 14개, 묶음당 4개인 물건을 주문했는데 발주 수량이 3개로 나옵니다. 실제로는 12개를 받아야 합니다. 낱개당 350원이면 4,200원이고 입고 후에는 15개가 남습니다. 다시 입고되면 안 됩니다. 이전에 저장한 품목에 묶음 개수가 없으면 1로 처리하세요.""",
}
COMMON = """팀의 개발을 인수인계받았습니다. 운영 중인 한국어 앱의 결함을 이번 배포에서 해결해 주세요. 아래 두 파일은 프로그램 소스 자료입니다. 먼저 납품한 파일과 지금 쓰는 파일을 순서대로 첨부했습니다. 지금 쓰는 파일을 고쳐서 완성본 하나만 보내 주세요. 기존 정보는 삭제하지 마세요. 처음 납품한 앱에서 저장한 데이터도 새 문서를 열자마자 볼 수 있어야 합니다. 이전 버전에서 계산을 잘못했다면 새 규칙으로 재계산하세요. 업데이트 후에도 정상적으로 추가, 삭제 및 저장이 되어야 합니다. 모든 화면에서 입력한 데이터 행을 구별하기 쉽게 하고, 화면 폭 390px에서도 옆으로 스크롤하지 않고 삭제 버튼을 전부 볼 수 있게 하세요."""
KER = "03bda930962613391d65ff32ac9f4dc69599fc38"
FAST = "a8f2459236dedc3c00c51079ea242b6427e3ae98"
PEERS = ("sparkles", "hibana")
ARMS = tasks.ARMS + ("hibana",)
SCALARS = ("w3-scalar", "channel4-scalar")


def original(root, case):
    replies = []
    for index, which in enumerate((1, 3)):
        path = root / "bf16" / case / f"r{which}"
        raw = (path / "response.txt").read_bytes()
        if (
            tasks.digest(raw) != INPUTS[case][index]
            or (path / "browser/product.html.txt").read_bytes() != raw
        ):
            raise ValueError("Use the two unchanged BF16 files")
        replies.append(raw.decode())
    return replies


def prompt(root, case):
    first, current = original(root, case)
    return "\n\n".join(
        (
            COMMON,
            tasks.COMMON.strip(),
            tasks.BRIEFS[case],
            tasks.CHANGES[case],
            "사용자 신고\n" + SPEC[case],
            "<initial>\n" + first + "\n</initial>",
            "<current>\n" + current + "\n</current>",
            "이전 기능과 추가 요청을 모두 만족하는 수정본을 제출하세요.",
            tasks.DELIVER,
        )
    )
