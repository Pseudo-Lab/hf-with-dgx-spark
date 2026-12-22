"""Small fixed decision prompts. This is a sensitivity check, not a quality benchmark."""

BOOL = ["false", "true"]
SCALE = list("012345")
CASES = (
    (
        "noul",
        "A box holds 15 pencils. Seven are taken out.",
        "Are eight left?",
        BOOL,
        1,
    ),
    (
        "noul",
        "A meeting was moved from Tuesday to Friday.",
        "Is the final date Tuesday?",
        BOOL,
        0,
    ),
    (
        "noul",
        "버스가 오전 9시 40분에 출발해 35분 뒤 도착했다.",
        "오전 10시 이후에 도착했나요?",
        BOOL,
        1,
    ),
    ("noul", "검은 가방은 흰 가방보다 가볍다.", "검은 가방이 더 무거운가요?", BOOL, 0),
    (
        "choice",
        "The seats from left to right are Ada, Kai and Zoe.",
        "Who is in the middle?",
        ["Zoe", "Ada", "Kai"],
        2,
    ),
    (
        "choice",
        "A train left at 08:55 and arrived after 20 minutes.",
        "When did it arrive?",
        ["09:15", "09:25", "08:35"],
        0,
    ),
    (
        "choice",
        "서울에서 산 상자에는 빨강 2개, 파랑 4개, 초록 1개가 있다.",
        "어떤 색이 가장 많나요?",
        ["초록", "파랑", "빨강"],
        1,
    ),
    (
        "choice",
        "행사는 10시부터 11시 반까지 진행된다.",
        "전체 진행 시간은?",
        ["60분", "120분", "90분"],
        2,
    ),
    (
        "score",
        "The learner solved 3 of 5 tasks.",
        "Award one point per solved task. What is the score?",
        SCALE,
        3,
    ),
    (
        "score",
        "No answer was correct out of five.",
        "How many points, one per correct answer?",
        SCALE,
        0,
    ),
    (
        "score",
        "문항 다섯 개를 모두 맞혔다.",
        "한 문항에 1점이면 총점은 몇 점인가요?",
        SCALE,
        5,
    ),
    (
        "score",
        "성공한 시도가 두 번, 실패한 시도가 세 번이다.",
        "성공 한 번당 1점이고 감점은 없다. 점수는?",
        SCALE,
        2,
    ),
)


def format_prompt(kind, state, question, options):
    labels = [
        f"{chr(65 + i)}) {s}" if kind == "choice" else s for i, s in enumerate(options)
    ]
    return "\n".join(
        [
            f"[kind] {kind}",
            f"[state] {state}",
            f"[question] {question}",
            "[options]",
            *labels,
            "[decision]:",
        ]
    )
