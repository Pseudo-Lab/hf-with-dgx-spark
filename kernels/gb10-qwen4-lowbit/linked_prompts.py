"""Fresh sequence tasks for cyclic drafts and linked INT8 verification."""

import evidence as ev

TEXTS = {
    "csv": "Emit one plain CSV table with no header, no explanation, no code fences. Make 80 rows. Write the row number starting at 91, a comma, its double, another comma and a status word. Cycle the status words north, east, west starting with north in row 91.",
    "series": "Write the 96 Python assignments for a flat table table[0] through table[95], in increasing order. Each assigned integer equals 5 times its index plus 3. Output Python only, one explicit assignment per line, no loop or comprehension.",
    "korean": "1번부터 75번까지 순서대로 재고 목록을 출력해 줘. 각 줄에는 번호, 물품 코드, 수량을 써. 첫 줄은 1 | A | 12 이고, 물품 코드는 A와 B가 번갈아 나와. 수량은 한 줄마다 2개씩 늘어나. 설명 없이 목록만 써 줘.",
}
LIMIT = 1536


def render(tok):
    return {
        k: tok.apply_chat_template(
            [{"role": "user", "content": s}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        for k, s in TEXTS.items()
    }


def ledger(ids):
    return {
        k: {
            "length": len(v),
            "input": ev.fingerprint(v),
            "text": ev.fingerprint(TEXTS[k]),
        }
        for k, v in ids.items()
    }
