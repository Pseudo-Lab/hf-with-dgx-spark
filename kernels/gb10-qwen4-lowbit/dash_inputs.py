"""Parse just the two C1 prompt constants from a pinned sparkDash release."""

import hashlib
import json

import evidence as ev

VERSION = "cc44d3527e7ddd339f513bb205dce4f37072beff"
SOURCE = "a4a5b300411779de2c2f12a5b652d4702a3b2d6fdeca88421f26d8c7f0c23749"
LIMITS = {"code": 400, "prose": 400, "ko-table": 256, "ko-explain": 256}
LOCAL = {
    "ko-table": "설명 없이 마크다운 표만 작성해 줘. 열은 순번, 도시, 교통수단, 상태야. 데이터 행 50개를 채우고 순번만 101부터 150까지 바꿔. 모든 행의 도시는 서울, 교통수단은 자전거, 상태는 대여 가능이야.",
    "ko-explain": "비가 온 뒤 아스팔트 위에 생긴 물웅덩이에서 무지갯빛 무늬가 보이는 까닭을 중학생에게 설명해 줘. 비눗방울의 색과 어떻게 연결되는지도 예를 들어 줘.",
}


SHA = {
    "code": "4fc2fe1baae4c2462bc5b0029332814ab1847d706b2c8b36954e6465a4e1ff56",
    "prose": "3c40426dd4d293d122a2171772b81c010b724bc126608b30526859fa819d3bce",
    "ko-table": "91f48a1cefa592e99cd78a9a85be7262356d2e9146435df83853779b9c6edd5e",
    "ko-explain": "5c91efeb44433fac42f7028f2e06aadc8ca636c75019928a17f106b0c371123a",
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompts(path):
    raw = path.read_bytes()
    ev.check(hashlib.sha256(raw).hexdigest() == SOURCE, "Unexpected sparkDash source")
    # This script reads only quoted constants. It never executes JavaScript.
    lines = raw.decode("utf-8").splitlines()
    result = {}
    for task, source in (("code", lines[59:68]), ("prose", lines[54:56])):
        result[task] = "".join(json.loads(s.strip().rstrip("+; ")) for s in source)
    result.update(LOCAL)
    ev.check({k: digest(t) for k, t in result.items()} == SHA, "Changed prompt")
    return result
