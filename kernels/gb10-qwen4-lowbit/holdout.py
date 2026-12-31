"""Fixed second evaluation. No text, labels, activations or losses go into conversion."""

import csv
import hashlib
import random
import re
import unicodedata
from pathlib import Path

import evidence as ev

SEED = 74119
INPUT_SHA = "117bc7fe13970c102f02823dc2b659cfd45645b857480b3e69c8620b87c7fdd2"
# The original history test has only 38 unused distinct normalized prompts.
# Education has 50. Allocate the 12 remaining slots equally to the three
# subjects with spare questions. No model output is used in this choice.
COUNTS = dict(zip(ev.SUBJECTS, (54, 54, 50, 38, 54), strict=True))
KOREAN = (
    "kuotient/gsm8k-ko",
    "0b63c02fedcdf506c2f98396659084da83471d1a",
    "data/test-00000-of-00001.parquet",
    "c5c0fd5075ae8849401dfdf3c95d9b8802c99805d830d47890c8f52dfbc3fe59",
)
ENGLISH = (
    "openai/gsm8k",
    "740312add88f781978c0658806c59bc2815b9866",
    "main/test-00000-of-00001.parquet",
    "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
)
INSTRUCTIONS = {
    "ko": "문제를 풀고 계산 과정을 짧게 보여 주세요. 마지막 줄에는 #### 뒤에 최종 정수 답만 적으세요. 단위나 다른 기호는 쓰지 마세요.",
    "en": "Solve the problem and show your calculations briefly. On the last line, put #### followed only by the final integer answer. Do not include units or other symbols.",
}
# A strict final line, with normal thousands separators permitted. No searching
# in earlier reasoning for an occurrence of the answer. Also report a looser
# last-number diagnostic for sensitivity to formatting, never as the main grade.
INTEGER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
FINAL = re.compile(rf"####[ \t]*({INTEGER})")
NUMBER = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
LIMITS = {"kmmlu": 32, "ko": 384, "en": 384}


def clean(value):
    return int(value.replace(",", ""))


def arithmetic(text, gold, eos):
    lines = text.strip().splitlines()
    match = FINAL.fullmatch(lines[-1].strip()) if lines else None
    numbers = NUMBER.findall(text)
    later = numbers[-1].rstrip(",") if numbers else ""
    relaxed = (
        bool(re.fullmatch(INTEGER + r"(?:\.0+)?", later))
        and clean(later.split(".")[0]) == gold
    )
    return {
        "tagged": match is not None,
        "correct": bool(eos and match and clean(match[1]) == gold),
        "last_number": eos and relaxed,
    }


def word_problems():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def read(spec):
        name, rev, file, digest = spec
        path = Path(
            hf_hub_download(
                name, file, repo_type="dataset", revision=rev, local_files_only=True
            )
        )
        ev.check(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            "Changed arithmetic file",
        )
        return pq.read_table(path).to_pylist()

    ko, en = read(KOREAN), read(ENGLISH)
    ev.check(len(ko) == len(en) == 1319, "Unexpected test size")
    for a, b in zip(ko, en, strict=True):
        ev.check(
            a["question_en"] == b["question"]
            and a["answer_en"] == b["answer"]
            and a["answer"].rsplit("#### ", 1)[1] == b["answer"].rsplit("#### ", 1)[1],
            "Question or label translation not paired",
        )
    for i in sorted(random.Random(SEED).sample(range(len(ko)), 100)):
        gold = clean(en[i]["answer"].rsplit("#### ", 1)[1])
        for lang, rows in (("ko", ko), ("en", en)):
            yield (
                lang,
                "arithmetic",
                i,
                rows[i]["question"] + "\n\n" + INSTRUCTIONS[lang],
                gold,
            )


def normalized(prompt):
    # Some KMMLU rows repeat a question at another index. Ignore whitespace,
    # Unicode width and casing for de-duplication, never for grading.
    return "".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def unique_draw(data, preferred, unused, used, subject, q):
    # Preserve the initial deterministic draw wherever possible. Replacement
    # ordering has an independent RNG so no later subject is reshuffled.
    remaining = sorted(set(unused) - set(preferred))
    random.Random(f"{SEED}/{subject}").shuffle(remaining)
    chosen = []
    for row in [*sorted(preferred), *remaining]:
        item = data[row]
        options = "\n".join(f"{c}. {item[c]}" for c in q.LETTERS)
        prompt = (
            "다음 객관식 문제를 풀고 정답 하나를 A, B, C, D 중 한 글자로만 답하세요.\n\n"
            + item["question"]
            + "\n"
            + options
        )
        key = normalized(prompt)
        if key in used:
            continue
        used.add(key)
        chosen.append((row, prompt))
        if len(chosen) == COUNTS[subject]:
            return sorted(chosen)
    raise ValueError("Insufficient unique KMMLU questions")


def questions(q):
    from huggingface_hub import hf_hub_download

    prior = list(q.questions())
    seen = {(s, i) for s, i, _, _ in prior}
    used = {normalized(p) for _, _, p, _ in prior}
    rng = random.Random(SEED)
    for subject in q.SUBJECTS:
        name = f"data/{subject}-test.csv"
        file = hf_hub_download(
            q.DATASET,
            name,
            repo_type="dataset",
            revision=q.DATA_REV,
            local_files_only=True,
        )
        with open(file, encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        unused = [i for i in range(len(data)) if (subject, i) not in seen]
        for row, prompt in unique_draw(
            data, rng.sample(unused, 50), unused, used, subject, q
        ):
            yield "kmmlu", subject, row, prompt, q.LETTERS[int(data[row]["answer"]) - 1]
    yield from word_problems()


def validate(data, base):
    import json

    previous = {
        (x["subject"], x["row"])
        for x in map(json.loads, ev.PREVIOUS.read_text().splitlines())
    }
    rows, ref = data["results"], base["results"]
    ev.check(
        len(rows) == len(ref) == 450 and base["profile"] == "reference",
        "Incomplete evaluation",
    )
    ev.check(data["protocol"] == base["protocol"], "Evaluation protocol changed")
    ev.check(data["revision"] == base["revision"] == ev.REVISION, "Wrong checkpoint")
    if data["profile"] in ev.EXACT:
        ev.check(rows == ref, "Original generation changed")
    ev.check(
        ev.fingerprint([r["ids_sha256"] for r in rows]) == INPUT_SHA,
        "Unexpected evaluation prompt digest",
    )
    inputs = {r["ids_sha256"] for r in rows}
    dev = ev.read(ev.OUT / "reference.json")["quality"]
    used = {r["ids_sha256"] for r in dev["kmmlu"] + dev["checks"]}
    used.update(sha for _, sha in ev.CASES.values())
    ev.check(
        len(inputs) == 450 and not inputs.intersection(used),
        "Repeated tokenized question",
    )
    groups = {}
    for x, y in zip(rows, ref, strict=True):
        k = x["task"]
        ev.check(
            all(x[key] == y[key] for key in ("task", "subject", "row", "ids_sha256")),
            "Unpaired evaluation",
        )
        ev.sha(x["ids_sha256"])
        ev.sha(x["logits_sha256"])
        ev.sha(x["output_sha256"])
        ev.check(
            0 < x["length"] <= LIMITS[k] and (x["eos"] or x["length"] == LIMITS[k]),
            "Bad stop",
        )
        ev.check(type(x["correct"]) is bool and type(x["eos"]) is bool, "Bad grade")
        if k == "kmmlu":
            ev.check(
                (x["subject"], x["row"]) not in previous, "Overlapping KMMLU items"
            )
            keys = ("correct", "first", "choice")
        else:
            ev.check(
                not x["correct"] or (x["tagged"] and x["eos"] and x["last_number"]),
                "Bad arithmetic grade",
            )
            keys = ("correct", "last_number", "tagged")
        if x["output_sha256"] == y["output_sha256"]:
            ev.check(x["correct"] == y["correct"], "Same answer got a different grade")
        g = groups.setdefault(k, {"x": [], "y": [], "keys": keys})
        g["x"].append(x)
        g["y"].append(y)
    indices = set(random.Random(SEED).sample(range(1319), 100))
    for k in ("ko", "en"):
        ev.check(
            len(groups[k]["x"]) == 100
            and {r["row"] for r in groups[k]["x"]} == indices,
            "Arithmetic sample",
        )
    test = groups["kmmlu"]["x"]
    for subject in ev.SUBJECTS:
        ev.check(
            len({r["row"] for r in test if r["subject"] == subject}) == COUNTS[subject],
            "KMMLU sample",
        )
    return {
        k: {
            **{name: ev.transitions(g["y"], g["x"], name) for name in g["keys"]},
            "same_output": sum(
                x["output_sha256"] == y["output_sha256"]
                for x, y in zip(g["x"], g["y"], strict=True)
            ),
            "finished": sum(x["eos"] for x in g["x"]),
            "tokens": sum(x["length"] for x in g["x"]),
        }
        for k, g in groups.items()
    }
