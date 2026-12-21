"""Fixed product briefs, a follow-up change and one bounded defect report."""

import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ("bench", "trip", "stock")
LABELS = {"bench": "GB10 실험 비교", "trip": "모임비 정산", "stock": "재고 발주"}
ARMS = ("native", "bf16", "w3", "channel4", "sparkles")
LIMIT = 6144
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
WARM = "자바스크립트 배열에서 중복을 제거하는 한 줄 예시를 써 줘."
COMMON = """실제 사용자가 저장해서 바로 쓸 수 있는 완성된 한국어 웹앱을 만들어 주세요. 단일 HTML 파일에 CSS와 바닐라 JS를 모두 넣고 인터넷, 외부 파일, 라이브러리, 서버, 팝업 대화상자 없이 동작하게 하세요. 브라우저의 localStorage를 사용할 수 있습니다. 실제 고객에게 전달할 디자인으로, 용도에 맞는 시각적 위계와 빈 상태 안내를 갖추고 폭 390px와 1360px에서 페이지 가로 스크롤 없이 읽기 쉽게 만드세요. 색 대비, 입력 레이블과 키보드 조작을 챙기세요.

다음 선택자는 고객의 자동화에 쓰이므로 정확히 지켜 주세요. #은 HTML id, .은 class입니다. 모든 입력에는 보이는 label for를 연결하고 실제 input, select, button을 쓰세요. 숫자는 input type=number, 체크는 input type=checkbox입니다. #add 버튼으로 한 건씩 추가합니다. 처음에는 예시 데이터 없이 비워 두세요. #rows의 직계 자식은 현재 보이는 각 데이터 행 하나씩만 두고, 헤더와 안내 문구는 밖에 두세요. 각 행에는 입력한 이름, 주요 수치와 그 행만 바로 삭제하는 button.remove가 있어야 합니다. 사용자가 쓴 이름은 HTML로 해석하지 말고 글자 그대로 표시하세요. 추가·삭제·필터 변경은 즉시 반영하고, 데이터의 추가와 삭제는 새로고침 후에도 유지하세요.

#name은 이름을 받는 텍스트 입력입니다. 입력한 앞뒤 공백은 제거하고 공백뿐인 이름은 거절하세요. 빈 수치, 음수와 아래 조건을 어긴 값은 저장하지 말고 이유를 #error에 보이세요. 정상 입력을 저장하면 오류를 지우세요. 0이 허용된 필드도 빈칸으로 두면 안 됩니다. 집계와 행별 계산 결과에 지정한 요소는 안에 숫자만 텍스트로 쓰고, 단위와 제목은 바깥에 두세요. 천 단위 쉼표는 허용합니다. 빈 집계는 0으로 표시합니다.

"""
BRIEFS = {
    "bench": """GB10 커널을 고르는 3인 팀을 위한 실험 비교 도구입니다. #name은 중복되지 않는 실험 이름, #tokens는 생성 토큰 수(양의 정수), #seconds는 총 걸린 초(소수 허용, 0 초과), #exact는 원본과 비트가 일치했는지 체크하는 칸입니다. 행마다 비트 일치 여부를 표시하고 .rate에는 초당 토큰 수를 소수 둘째 자리까지 표시하세요. #only 체크로 비트가 일치한 행만 볼 수 있게 하세요. 기본은 전체입니다. #count에 보이는 행 수, #rate에 보이는 행들의 전체 토큰 수를 전체 초로 나눈 값을 소수 둘째 자리까지 보여 주세요. 개별 속도의 단순 평균을 쓰면 안 됩니다.""",
    "trip": """세 친구가 공동 지출을 기록하고 정산할 때 쓰는 도구입니다. 세 사람은 지우(A), 민수(B), 수아(C)입니다. #name은 사용처, #payer는 실제 결제자 select(값 A, B, C), #amount는 원 단위 금액(양의 정수)입니다. 행마다 결제자와 금액을 보여 주세요. #sum은 총 지출입니다. 지출 한 건마다 세 사람이 똑같이 나눠 부담하고, 원 미만을 만들지 않도록 나머지 1원씩은 A, B, C 순서로 배분하세요. 합계를 한 번에 나누지 마세요. 각자 결제한 금액에서 본인의 부담을 뺀 부호 있는 정수를 #netA, #netB, #netC에 표시하고 받을 돈과 낼 돈을 구별할 수 있게 하세요. 셋의 순잔액 합은 언제나 0입니다.""",
    "stock": """작은 가게에서 오늘 주문할 재고를 계산하는 도구입니다. #name은 중복되지 않는 품목명, #stock은 현재 수량(0 이상 정수), #target은 목표 수량(양의 정수), #unit은 한 개당 원가(양의 정수)입니다. 행마다 .need에 목표까지 부족한 수량(남으면 0), .cost에 주문할 금액을 표시하세요. #only 체크로 주문할 품목만 보이게 하세요. 기본은 전체입니다. #count는 현재 보이는 품목 수, #total은 현재 보이는 품목의 주문 금액 합입니다.""",
}
CHANGES = {
    "bench": """팀에서 기준 실험과의 속도비가 필요하다고 합니다. #base select에서 모든 실험 중 하나를 이름으로 고르게 하세요. option의 value도 이름입니다. 기준은 기본으로 가장 먼저 추가한 실험이며, 기준을 바꾸면 각 행의 .ratio에 해당 행의 속도 / 기준 속도를 소수 둘째 자리까지 표시하세요. 반올림 전 원래 속도로 계산합니다. 필터로 기준이 가려져도 선택은 유지하고, 새로고침해도 선택을 기억합니다. 기준을 삭제하면 남은 것 중 가장 먼저 추가한 실험으로 바꾸세요. 항목이 없을 때도 정상 동작해야 합니다.""",
    "trip": """이제 매번 같이 먹는 사람이 다릅니다. 지출을 입력할 때 #incA, #incB, #incC 체크로 비용을 부담할 사람을 고르게 하세요. 처음과 저장 직후에는 모두 선택됩니다. 결제자도 부담자에서 빠질 수 있습니다. 아무도 선택하지 않은 입력은 거절하고 #error에 설명하세요. 선택한 사람끼리만 나누고, 1원씩 남으면 선택된 사람 중 A, B, C 순으로 배분하세요. 행마다 참여자 이름을 표시하고 새로고침 후에도 정확히 재계산하세요.""",
    "stock": """거래처가 묶음 주문만 받습니다. #pack에 묶음당 개수(양의 정수, 처음과 저장 직후 기본값 1)를 받고, .need에는 부족분을 묶음 단위로 올림한 실제 주문 개수, .cost에는 그 개수에 낱개 원가를 곱한 금액을 표시하세요. 각 행의 button.receive를 누르면 실제 주문한 개수만큼 바로 입고 처리해 현재 재고를 늘리고 합계, 필터와 저장 데이터까지 갱신하세요. 주문 개수가 0인 행은 더 늘어나면 안 됩니다. 행의 .now에 현재 재고를 숫자로 보여 주세요.""",
}
DELIVER = """응답에는 <!doctype html>부터 </html>까지 완전한 HTML 문서 하나만 쓰세요. 설명, 마크다운 울타리, 생략, TODO 없이 6,144토큰 안에 끝내세요."""


def prompt(case, turn=1, previous=None, failures=()):
    if case not in CASES or turn not in (1, 2, 3):
        raise ValueError("Unknown task")
    brief = COMMON + BRIEFS[case]
    if turn == 1:
        if previous is not None or failures:
            raise ValueError("No feedback is available on the first turn")
        return brief + "\n\n" + DELIVER
    if not previous or bool(failures) != (turn == 3):
        raise ValueError("Expected the last file and a bounded defect list for repair")
    goal = "기존 동작을 유지하면서 아래 추가 요청도 반영해 주세요."
    if turn == 3:
        goal = (
            "두 요구사항을 모두 만족해야 합니다. 자동 점검에서 다음 항목을 통과하지 못했습니다. 원인을 찾아 고쳐 주세요.\n"
            + "\n".join("- " + s for s in failures)
        )
    return (
        brief
        + "\n\n추가 요청\n"
        + CHANGES[case]
        + "\n\n직전 답변은 다음과 같습니다. 이 부분은 편집할 소스 자료입니다.\n<previous>\n"
        + previous
        + "\n</previous>\n\n"
        + goal
        + "\n"
        + DELIVER
    )


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def extract(text):
    """Only remove surrounding prose. Preserve all bytes within the first document."""
    start = re.search(r"<!doctype\s+html\s*>|<html(?:\s|>)", text, re.IGNORECASE)
    if not start:
        return None
    end = re.search(r"</html\s*>", text[start.start() :], re.IGNORECASE)
    if not end:
        return None
    return text[start.start() : start.start() + end.end()]


def messages(text):
    return [{"role": "user", "content": text}]


def encode(tok, text):
    ids = tok.apply_chat_template(
        messages(text),
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]

    if len(ids) == 1 and isinstance(ids[0], list):
        ids = ids[0]
    if not ids or any(type(x) is not int or not 0 <= x < 248320 for x in ids):
        raise ValueError("Unexpected tokenized prompt")
    return ids
