"""Two real bug reports, two response formats and one exact patch operation."""

import json
import re
from pathlib import Path

import tasks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KREW = "b4284b4939bf6b1f35a502703a17df4e85ca98b5"
PROFILES = ("bf16", "w3", "channel4", "sparkles", "hibana", "native")
SCALARS = ("w3-scalar", "channel4-scalar")
PEERS = ("sparkles", "hibana")
CASES = ("bench", "stock")
WAYS = ("file", "patch")
ORDER = (("bench", "file"), ("stock", "patch"), ("stock", "file"), ("bench", "patch"))
LOCK = {
    "bench": "ce18c65f2cea242667abfdb5897a769b8feb405151914b967f69ad7cb8cabdae",
    "stock": "9d0971fcb40dd132484b096bdf34a7c40a0667d2fc585df4bb6500b1f450f5b4",
}
ISSUE = {
    "bench": """실험을 저장할 때 6.25초, 2.125초가 거부됩니다. 총 걸린 초는 0보다 큰 유한한 수이면 소수 자릿수 제한 없이 저장하고 입력한 값의 정밀도를 보존해야 합니다. 짧은 0.001초도 유효합니다. 처리량과 속도비 결과만 소수 둘째 자리까지 보여 주세요. 6.9토큰이나 음수 토큰은 여전히 거부하세요. 필터, 선택한 기준, 삭제, 새로고침, 예전 기록 복원이 모두 유지되어야 합니다. 모바일에서도 가로 스크롤 없이 각 행의 삭제 버튼 전체가 보여야 합니다.""",
    "stock": """목표를 채우는 데 필요한 묶음 수가 발주 수량으로 표시됩니다. 수량, 금액, 입고는 모두 낱개 단위이며 완전한 묶음 단위로만 살 수 있습니다. 예를 들어 현재 3개, 목표 14개, 한 묶음에 4개인 경우 발주 수량은 12개, 낱개당 350원이면 4,200원입니다. 입고 시 재고는 15개로 저장되고 즉시 다시 입고하면 안 됩니다. 재고가 목표 이상이면 발주량과 금액은 0입니다. 이전 데이터, 필터, 합계, 새로고침, 모바일 동작도 유지하세요.""",
}
RULE = """실제 배포를 앞둔 한국어 웹앱을 고치세요. 아래 신고만 해결하는 가장 작은 변경을 원합니다. 기존 구조, 디자인, 입력 규칙, id와 class, 저장 키와 정상 동작은 유지하세요. 실제 값으로 계산하고 특정 예시에만 맞춘 분기를 만들지 마세요. 외부 의존성, 네트워크 요청, 팝업, 실행 안내나 설명을 추가하지 마세요."""
BEGIN, SEPARATOR, END = "<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"
FORMAT = {
    "file": "수정한 문서 전체를 <!DOCTYPE html>부터 </html>까지 한 번만 출력하세요. 마크다운이나 설명은 포함하지 마세요.",
    "patch": f"""기계적으로 적용할 연속된 교체 블록만 출력하세요. 기존 파일 전체나 마크다운, 설명은 출력하지 마세요. 한 블록의 형식은 다음과 같습니다.
{BEGIN}
바꿀 원문 줄 전체
{SEPARATOR}
교체할 새 줄 전체
{END}
SEARCH에는 원본에 정확히 한 번 등장하는 연속된 줄을 공백과 기호까지 그대로 복사하세요. REPLACE는 바뀐 부분의 완전한 줄입니다. 삭제할 때에는 ======= 다음 줄에 바로 >>>>>>> REPLACE를 씁니다. 최대 12개까지 작성하고 여러 블록은 원본에서 서로 겹치지 않아야 합니다.""",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def frozen(updates, case):
    folder = updates / "bf16" / case
    raw = (folder / "browser/product.html.txt").read_bytes()
    check(
        tasks.digest(raw) == LOCK[case]
        and raw == (folder / "response.txt").read_bytes(),
        "Unexpected release source",
    )
    body = raw.decode()
    check(
        tasks.extract(body) == body and "\r" not in body,
        "Expected a complete LF document",
    )
    return body


def prompt(source, case, way):
    check(
        way in WAYS and tasks.digest(source.encode()) == LOCK[case], "Unexpected ticket"
    )
    return "\n\n".join(
        (
            RULE,
            "결함 신고\n" + ISSUE[case],
            "현재 파일\n" + source,
            "제출 방식\n" + FORMAT[way],
        )
    )


def submitted(source, answer, way):
    """All spans refer to whole lines of the original. Never execute the reply."""
    check(way in WAYS, "format")
    check(len(answer.encode()) <= 700_000, "size")
    msg = answer.strip("\n")
    if msg.startswith(("~~~", chr(96) * 3)):
        rows = msg.split("\n")
        check(
            len(rows) > 2
            and rows[-1] == rows[0][:3]
            and re.fullmatch("[a-zA-Z0-9_-]*", rows[0][3:]),
            "fence",
        )
        msg = "\n".join(rows[1:-1])
    check(bool(msg) and "\r" not in msg and "\0" not in msg, "characters")
    if way == "file":
        result = msg
        edits = []
    else:
        begin, middle, end = BEGIN, SEPARATOR, END
        original = source.split("\n")
        blocks = msg.split("\n")
        spans = []
        i = 0
        while i < len(blocks):
            check(len(spans) < 12 and blocks[i] == begin, "opening")
            i += 1
            start = i
            while i < len(blocks) and blocks[i] not in (begin, middle, end):
                i += 1
            check(i < len(blocks) and blocks[i] == middle and i > start, "split")
            old = blocks[start:i]
            i += 1
            start = i
            while i < len(blocks) and blocks[i] not in (begin, middle, end):
                i += 1
            check(i < len(blocks) and blocks[i] == end, "closing")
            new = blocks[start:i]
            i += 1
            check(any(r.strip() for r in old) and new != old, "empty")
            positions = [
                j
                for j, v in enumerate(original)
                if v == old[0] and original[j : j + len(old)] == old
            ]
            check(len(positions) == 1, "unique")
            lo = positions[0]
            spans.append((lo, lo + len(old), new))
            while i < len(blocks) and not blocks[i].strip():
                i += 1
        check(bool(spans), "missing")
        edits = []
        pos = 0
        target = []
        for lo, hi, replacement in sorted(spans):
            check(pos <= lo, "overlap")
            target.extend(original[pos:lo])
            target.extend(replacement)
            pos = hi
            edits.append(
                {"start": lo + 1, "removed": hi - lo, "added": len(replacement)}
            )
        target.extend(original[pos:])
        result = "\n".join(target)
    check(tasks.extract(result) == result, "document")
    check(result != source, "unchanged")
    return result, edits


def apply(source, answer, way):
    try:
        raw, edits = submitted(source, answer, way)
    except ValueError as e:
        return None, {"error": str(e), "edits": [], "sha256": None}
    return raw, {"error": None, "edits": edits, "sha256": tasks.digest(raw.encode())}


def read(path):
    return json.loads(path.read_bytes())
