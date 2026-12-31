"""Deterministic Korean prompts with known lengths around sparse attention cutoffs."""

import hashlib

# The task at the end is identical across all cache lengths.
LENGTH = {4096: 2045, 8192: 4093, 16384: 8195, 32768: 32257}
MAXIMUM = {"table": 512, "explain": 256}
TASKS = {
    "table": "설명 없이 마크다운 표만 작성해 줘. 열은 순번, 도시, 교통수단, 상태야. 데이터 행 50개를 채우고 순번만 101부터 150까지 바꿔. 모든 행의 도시는 서울, 교통수단은 자전거, 상태는 대여 가능이야.",
    "explain": "자전거 공유 서비스에서 시간대에 따라 대여 가능한 자전거 수가 달라지는 까닭과, 자전거가 한곳에 몰리는 문제를 어떻게 완화할지 중학생에게 설명해 줘.",
}


def rows(capacity):
    return ("table", "explain") if capacity in (4096, 16384) else ("table",)


def reference(count):
    return "".join(
        f"{i + 1:04d} | {i % 24:02d}시 | 거치대 {(i * 17) % 97:02d} | {1 + (13 * i) % 23:02d}대\n"
        for i in range(count)
    )


def content(task, size, pad):
    return (
        "다음은 자전거 대여 기록의 예시야.\n"
        + reference(size)
        + "기록 번호 "
        + ("7" * pad)
        + "\n\n"
        + "지금부터는 새 요청이야.\n"
        + TASKS[task]
    )


PINS = {
    "4096-table": {
        "rows": 87,
        "pad": 18,
        "sha256": "a1d86e3c2f9c3076de23f1dc6c22ac66189b7114e63a98dbf1c6c4051b6716e9",
        "ids": "bb3d72537c465e0e4467680cc17f0248bed398a9d6f11a9ab13f34c4fd62c081",
        "length": 2045,
    },
    "4096-explain": {
        "rows": 89,
        "pad": 3,
        "sha256": "f6db398cecb41f6c5f2f8a0ec160fd6e20d07f4773a19c793ef38ae6f6162c36",
        "ids": "c590d417e44feb28b6bc97274aba979da1940e8ab249126f377cf08270332ca4",
        "length": 2045,
    },
    "8192-table": {
        "rows": 180,
        "pad": 20,
        "sha256": "49c42b86406084e071cf253f6cfca58e81e417a811a4610e0080fb9626d7da71",
        "ids": "a59bd7abc9ed5068c35198adf1d1e061185e3a035824681d514f01dba605bae0",
        "length": 4093,
    },
    "16384-table": {
        "rows": 367,
        "pad": 8,
        "sha256": "6390f1dc880bb6cbf95393d9df364638f35569171c6709f18cef6e0bb7237d02",
        "ids": "687a5e4a3af80513cb4919e36900b65b65bd8104c8a7a62693ae4ca9c64476e4",
        "length": 8195,
    },
    "16384-explain": {
        "rows": 368,
        "pad": 15,
        "sha256": "1716f3fa0ff7042b886e3ebb4537191c2675d8cbaf90824b8fb3bd7c66ea04be",
        "ids": "92c2b1df571c211c28b68f5d56047d9cb2df72c7ef047086f428f393d27b1497",
        "length": 8195,
    },
    "32768-table": {
        "rows": 1461,
        "pad": 2,
        "sha256": "73c97da55c03e06471fb67029cd3300afe205cdc5120d35fb8fb496645c2dac9",
        "ids": "aa0ca5c65c651b5ea16e735d239fb4768c32be9390c3f6931abdc55308fc62a3",
        "length": 32257,
    },
}


def prompt(cap, task):
    record = PINS[f"{cap}-{task}"]
    text = content(task, record["rows"], record["pad"])
    if hashlib.sha256(text.encode()).hexdigest() != record["sha256"]:
        raise ValueError("Changed ranked prompt")
    return text


def metadata(cap):
    result = {}
    for task in rows(cap):
        prompt(cap, task)
        record = PINS[f"{cap}-{task}"]
        if record["length"] != LENGTH[cap] or LENGTH[cap] + MAXIMUM[task] - 1 > cap:
            raise ValueError("Incorrect prompt length")
        result[task] = record
    return result
