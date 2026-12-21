"""User-facing acceptance criteria. The repair prompt gets names, never test data."""

import tasks

CORE = {
    "empty": "빈 화면, 기본 입력 요소와 초기 집계",
    "add": "정상 입력 세 건을 모두 표시하고 정확히 집계",
    "math": "경계값을 포함한 행별 계산과 전체 집계",
    "view": "필터 전환과 부분 집계 또는 결제자별 순잔액",
    "delete": "가운데 행만 삭제하고 나머지 두 건을 재계산",
    "persist": "추가한 항목과 삭제 결과를 새로고침 뒤 복원",
    "invalid": "공백 이름, 비어 있는 수치, 음수 모두 저장 거부 및 오류 표시",
    "domain": "허용하지 않는 수치와 중복 조건 거부 및 정상 입력 시 오류 해제",
    "literal": "공백을 제거한 이름을 HTML이 아닌 텍스트로 표시",
    "clean": "인터넷 요청, 팝업, 스크립트 오류 없이 동작",
}
CHANGES = {
    "bench": {
        "choose": "기본 기준 실험과 반올림 전 속도비, 기준 바꾸기",
        "hold": "필터로 숨겨도 기준 유지 및 새로고침 복원",
        "fallback": "기준 실험 삭제 후 가장 먼저 추가한 남은 실험으로 전환",
    },
    "trip": {
        "split": "결제자를 제외하고도 선택한 사람끼리만 1원 단위로 정산",
        "none": "참여자 0명은 거절하고 저장 직후에는 3명 선택",
        "restore": "서로 다른 참여자 조합과 결제자별 잔액을 저장 후 복원",
    },
    "stock": {
        "pack": "묶음 올림과 단가 적용, 저장 후 기본 묶음 수 복구",
        "receive": "입고 시 재고와 주문 합계 변경, 필터까지 반영",
        "again": "입고 결과를 새로고침 후 복원하고 이중 입고 방지",
    },
}
USABILITY = {
    "label": "모든 입력에 보이는 label for가 연결됨",
    "keyboard": "탭으로 추가 버튼에 접근하고 Enter로 저장",
    "desktop": "1360px에서 세 건을 다루고 페이지 가로 스크롤 없음",
    "mobile": "390px에서 세 건을 다루고 페이지 가로 스크롤 없음",
}


def rubric(case, turn):
    if case not in tasks.CASES or turn not in (1, 2, 3):
        raise ValueError("Unknown task")
    return CORE | (CHANGES[case] if turn != 1 else {}) | USABILITY


def feedback(case, turn, passed):
    names = rubric(case, turn)
    if set(passed) != set(names) or any(type(v) is not bool for v in passed.values()):
        raise ValueError("Wrong rubric")
    return [desc for key, desc in names.items() if not passed[key]]


def release(case, turn, passed):
    return not feedback(case, turn, passed)
