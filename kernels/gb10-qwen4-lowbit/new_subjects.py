"""Pin a separate KMMLU test before decoding. No question text or key is stored."""

import argparse
import csv
import hashlib
from pathlib import Path

import evidence as ev
import holdout

HUB = "HAERAE-HUB/KMMLU"
REVISION = "d61b3f19e552c576bf5960dd24289763edc36a88"
SUBJECTS = (
    "Electronics-Engineering",
    "Fashion",
    "Geomatics",
    "Interior-Architecture-and-Design",
    "Management",
    "Marketing",
    "Materials-Engineering",
    "Political-Science-and-Sociology",
    "Psychology",
    "Social-Welfare",
)
BLOBS = {
    "Computer-Science": "0eef397609184ac79e8a1aa741725580ee62488a",
    "Education": "a666d6cbf218f43f8ffb27c5c65050ad86a9fdcd",
    "Electronics-Engineering": "d1b37454b66f6ddebec840274429dee4775fbede",
    "Fashion": "577e03ced8774228dd8555549a801584856f8694",
    "Geomatics": "d64278b7b74ff61789b01ce5c72ec0f909016a71",
    "Information-Technology": "e8d3cbc9e853aca4c090efaf3074cdd8439dce9e",
    "Interior-Architecture-and-Design": "244d963a995a66c5b697d7dc4693201690422078",
    "Management": "930ae9f93f0679a686a88038f4047a6e8dfb4ff9",
    "Marketing": "061ed9f7eb87b12b998bbf09f92eb12eebfaab2b",
    "Materials-Engineering": "8373202c491abd5c22b3f7e985481abffa519365",
    "Political-Science-and-Sociology": "404df513ccc0c39d271725bad9dc649abbb029f4",
    "Psychology": "0629b9e52ebe96cc6c4b3acc1ef4e78bd1d4a5ac",
    "Social-Welfare": "6f600bbc95e0f996abaffd2494caa7b011862123",
    "korean-history": "6c707da03f3dcbd88d756a1363825d4c6756ce12",
    "math": "b08d8a328d66fca588dcca9221650e438a83971a",
}
SEED = "krew/gb10/kmmlu/new-subjects/74119"
ROWS = 100
COUNT = ROWS * len(SUBJECTS)
LIMIT = 32
CAPACITY = 2048
ARMS = ("reference", "lossless", "parity", "packet")
OUT = ev.OUT.parent / "new-subjects"
PLAN = OUT / "selection.json"
DIGEST = "efd3e7cfaffc5d60fce367e70d7689539a740b62cb650cdae04e8531264aef7f"
PROMPT = "다음 객관식 문제를 풀고 정답 하나를 A, B, C, D 중 한 글자로만 답하세요.\n\n"


def source(subject):
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            HUB,
            f"data/{subject}-test.csv",
            repo_type="dataset",
            revision=REVISION,
            local_files_only=True,
        )
    )
    raw = path.read_bytes()
    # Match the Git blob identifier at the pinned Hub revision.
    data = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
    ev.check(
        hashlib.sha1(data, usedforsecurity=False).hexdigest() == BLOBS[subject],
        f"Changed KMMLU source {subject}",
    )
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rank(subject, i):
    return hashlib.sha256(f"{SEED}/{subject}/{i}".encode()).digest()


def pick(data, subject, occupied, count=ROWS):
    chosen = []
    for i in sorted(range(len(data)), key=lambda i: rank(subject, i)):
        row = data[i]
        stem = holdout.normalized(row["question"])
        if not stem or stem in occupied:
            continue
        options = [holdout.normalized(row[x]) for x in "ABCD"]
        if not all(options) or len(set(options)) != 4:
            continue
        occupied.add(stem)
        chosen.append(i)
        if len(chosen) == count:
            return sorted(chosen)
    raise ValueError(f"Fewer than {count} distinct questions from {subject}")


def cases():
    seen = {
        holdout.normalized(r["question"]) for old in ev.SUBJECTS for r in source(old)
    }
    for subject in SUBJECTS:
        data = source(subject)
        for i in pick(data, subject, seen):
            r = data[i]
            ev.check(r["answer"] in ("1", "2", "3", "4"), "Invalid KMMLU label")
            opts = "\n".join(f"{c}. {r[c]}" for c in "ABCD")
            prompt = PROMPT + r["question"] + "\n" + opts
            yield "kmmlu", subject, i, prompt, "ABCD"[int(r["answer"]) - 1]


def select(tok):
    import json

    items = []
    texts = []
    key = []
    for _, subject, i, text, gold in cases():
        tokens = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        h = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        items.append([subject, i, len(tokens), h])
        texts.append(text)
        key.append(gold)
    return {
        "hub": HUB,
        "revision": REVISION,
        "blobs": BLOBS,
        "seed": SEED,
        "model": ev.REVISION,
        "subjects": list(SUBJECTS),
        "per_subject": ROWS,
        "limit": LIMIT,
        "arms": list(ARMS),
        "prompts": ev.fingerprint(texts),
        "key": ev.fingerprint(key),
        "items": items,
    }


def validate(d):
    ev.check(ev.fingerprint(d) == DIGEST, "Selection differs from the frozen draw")
    ev.check(
        d["hub"] == HUB
        and d["revision"] == REVISION
        and d["blobs"] == BLOBS
        and set(BLOBS) == set(ev.SUBJECTS) | set(SUBJECTS)
        and not set(SUBJECTS) & set(ev.SUBJECTS)
        and d["model"] == ev.REVISION
        and d["seed"] == SEED
        and d["arms"] == list(ARMS)
        and d["subjects"] == list(SUBJECTS)
        and d["per_subject"] == ROWS
        and d["limit"] == LIMIT,
        "Different dataset or design",
    )
    ev.sha(d["prompts"])
    ev.sha(d["key"])
    rows = d["items"]
    ev.check(
        len(rows) == COUNT == 1000 and len({r[3] for r in rows}) == COUNT,
        "Missing or duplicate inputs",
    )
    for j, subject in enumerate(SUBJECTS):
        panel = rows[j * ROWS : (j + 1) * ROWS]
        ev.check(
            [x[1] for x in panel] == sorted({x[1] for x in panel}),
            "Different order or index",
        )
        for name, i, size, h in panel:
            ev.sha(h)
            ev.check(
                name == subject
                and type(i) is int
                and i >= 0
                and type(size) is int
                and 1 < size <= CAPACITY - LIMIT + 1,
                "Invalid input",
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Recreate the exact input panel from the cached dataset and tokenizer, on CPU",
    )
    args = p.parse_args()
    plan = ev.read(PLAN)
    rows = validate(plan)
    if args.checkpoint:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            args.checkpoint / "tokenizer-compat", local_files_only=True
        )
        ev.check(select(tok) == plan, "Different prompts, labels or tokenization")
    print(len(rows), min(r[2] for r in rows), max(r[2] for r in rows), DIGEST)
