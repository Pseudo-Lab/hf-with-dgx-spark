"""Previously unused numbered records, with ambiguous and absent count controls."""

import evidence as ev

# Requested rows, first index, generation cap, leading count hint (None if absent).
SHAPES = {
    "inventory": (40, 0, 1024, 40),
    "lanes": (105, 9, 2048, 105),
    "assign": (179, 1, 4096, 179),
    "jsonl": (265, 100, 6144, 265),
    "distractor": (126, 1, 2048, 48),
    "words": (36, 1, 1024, None),
}
TASKS = {
    "inventory": "재고 목록을 정확히 40줄로 출력해 줘. 번호는 0부터 시작하고 창고 이름은 서울로 고정해. 수량은 5부터 시작해서 매번 3씩 늘려. 첫 줄은 0 | 서울 | 5 이고 둘째 줄은 1 | 서울 | 8 이야. 제목, 설명, 코드 블록 없이 목록만 써 줘.",
    "lanes": "Emit exactly 105 lines of CSV, without a header, explanation or code fences. The integer identifier starts at 9 and increases by one. The second field is twice the identifier. The last field is always ready. The first line is 9,18,ready and the second is 10,20,ready. No spaces.",
    "assign": "Write exactly 179 Python assignments, one per line. Start the index at 1 and increment it by one. Each value is seven times the index. Begin with values[1] = 7 then values[2] = 14 on the next line. Keep this spacing. No loops, comments, markdown or explanation.",
    "jsonl": 'Generate exactly 265 JSON Lines. The integer field n begins at 100 and increases by one. The integer field ok always equals 1. The first line is {"n":100,"ok":1} and the second is {"n":101,"ok":1}. Keep this spelling and key order. No spaces, list brackets, code fences or explanation.',
    "distractor": "This is archive 48. Never print the archive number as a heading. List exactly 126 entries, starting at 1 and incrementing by one. Each line has a three-digit zero-padded identifier followed by :open. Start with 001:open and then 002:open. Output the entries alone without formatting.",
    "words": "Write exactly thirty-six lines, each containing its number, a space and the word done. Start at one and increment by one per line. Use the format 1 done and then 2 done. No punctuation, title, code fences or explanation.",
}


def expected(k):
    n, start, _, _ = SHAPES[k]
    for i in range(start, start + n):
        yield {
            "inventory": f"{i} | 서울 | {5 + 3 * i}",
            "lanes": f"{i},{2 * i},ready",
            "assign": f"values[{i}] = {7 * i}",
            "jsonl": '{"n":' + str(i) + ',"ok":1}',
            "distractor": f"{i:03d}:open",
            "words": f"{i} done",
        }[k]


def grade(k, lines):
    ev.check(type(lines) is list, "Missing line digests")
    for s in lines:
        ev.sha(s)
    reference = list(map(ev.fingerprint, expected(k)))
    matched = sum(x == y for x, y in zip(lines, reference, strict=False))
    return {
        "expected": len(reference),
        "produced": len(lines),
        "matched": matched,
        "exact": reference == lines,
    }


def render(tok):
    return {
        k: tok.apply_chat_template(
            [{"role": "user", "content": s}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        for k, s in TASKS.items()
    }


def ledger(tokens):
    return {
        k: {
            "length": len(v),
            "tokens": ev.fingerprint(v),
            "text": ev.fingerprint(TASKS[k]),
        }
        for k, v in tokens.items()
    }


INPUTS = {
    "inventory": {
        "length": 107,
        "tokens": "9db96d5699c18cdfa0a6553cbfb5838986a4d1c9a5767d774ce535e16369c9b2",
        "text": "698eb2f97373ad59fb4dd0125a0dfe7f4821d132dcd7d53dec18ec5848cbce81",
    },
    "lanes": {
        "length": 97,
        "tokens": "340615cbc47b1f21d39628c87886241b3d5f8093658fb783424aeb11b4d412f2",
        "text": "62aa12ea056ab8465656287380dcd92222eb0e547900debafec84f7e9ee81ead",
    },
    "assign": {
        "length": 92,
        "tokens": "eefad19073ae2c641c02305f19b36a80438cb6de12117464d18722f8caf1e15d",
        "text": "3da80bda8af3ea0563add6f29961a799cbb71917e30d4d5f29f3efe1a5559302",
    },
    "jsonl": {
        "length": 104,
        "tokens": "e33aa1936c7de1b0116e2c387a24e7ab7024bc7323669a257cbaf90e7c1f5ff9",
        "text": "8d584bbaeb48a9b6ccc86c83c3624646014b1bf57a8e102327aaf86973503c16",
    },
    "distractor": {
        "length": 96,
        "tokens": "e9c5e43defc0cd6ce9f8e0b0c6b0dddff173898d71b3fd25f7b01f1130dc0825",
        "text": "85db67344e9f65c8eee5edb688290f5410a63f2078216491d9521bdd85f4ce01",
    },
    "words": {
        "length": 73,
        "tokens": "8fb696cb1c7a133db7dc1bf7be903640bccfdd745c2b9b7bf44fd922aaf2c1d2",
        "text": "1a21dac77450e3496a69a38b0e89be3996be297deb508e406ad088ec525d9a43",
    },
}
