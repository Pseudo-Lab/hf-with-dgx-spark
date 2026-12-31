"""Full-model quality checks on the previously benchmarked GB10 checkpoint."""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import GenerationConfig

import benchmark_model as b


def encode(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")


def greedy(model, limit):
    return GenerationConfig(
        do_sample=False,
        max_new_tokens=limit,
        use_cache=True,
        cache_implementation="dynamic",
        disable_compile=True,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )


def answer(model, tokenizer, inputs, limit):
    config = greedy(model, limit)
    out = model.generate(**inputs, generation_config=config)
    ids = out[0, inputs["input_ids"].shape[1] :].tolist()
    return {
        "length_with_eos": len(ids),
        "eos": ids[-1] in config.eos_token_id,
        "prefix_ids": ids[:32],
        "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "text": tokenizer.decode(ids, skip_special_tokens=True),
    }


@torch.inference_mode()
def answers(model, tokenizer, select, folder):
    limit = 3072
    result = {"limit": limit, "cases": {}}
    for name, prompt in b.PROMPTS.items():
        inputs = encode(tokenizer, prompt)
        result["cases"][name] = {}
        for mode in b.MODES:
            select(mode)
            row = answer(model, tokenizer, inputs, limit)
            result["cases"][name][mode] = row
            print(name, mode, row["length_with_eos"], row["eos"], file=sys.stderr)
            save(folder / "answers.json", result)


def save(path: Path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


DATASET = "HAERAE-HUB/KMMLU"
DATA_REV = "d61b3f19e552c576bf5960dd24289763edc36a88"
SUBJECTS = (
    "Computer-Science",
    "Information-Technology",
    "Education",
    "korean-history",
    "math",
)
LETTERS = "ABCD"


def questions():
    rng = random.Random(42)
    for subject in SUBJECTS:
        file = hf_hub_download(
            DATASET,
            f"data/{subject}-test.csv",
            revision=DATA_REV,
            repo_type="dataset",
            local_files_only=True,
        )
        with open(file, encoding="utf-8-sig") as src:
            data = list(csv.DictReader(src))
        for idx in sorted(rng.sample(range(len(data)), 50)):
            row = data[idx]
            options = "\n".join(f"{c}. {row[c]}" for c in LETTERS)
            prompt = (
                "다음 객관식 문제를 풀고 정답 하나를 A, B, C, D 중 한 글자로만 답하세요.\n\n"
                + row["question"]
                + "\n"
                + options
            )
            yield subject, idx, prompt, LETTERS[int(row["answer"]) - 1]


def grade_choices(scores, token, letters, gold):
    best = LETTERS[max(range(4), key=scores.__getitem__)]
    emitted = LETTERS[letters.index(token)] if token in letters else "other"
    return {
        "token": emitted,
        "correct": emitted == gold,
        "choice": best,
        "choice_correct": best == gold,
        "scores": scores,
    }


@torch.inference_mode()
def kmmlu(model, tokenizer, select, folder):
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Expected each letter to be one token")
    letters = [i[0] for i in ids]
    config = greedy(model, 1)
    config.return_dict_in_generate = config.output_scores = True
    with (folder / "kmmlu.jsonl").open("w") as target:
        for i, (subject, idx, prompt, gold) in enumerate(questions()):
            inputs = encode(tokenizer, prompt)
            row = {"subject": subject, "row": idx}
            for mode in b.MODES if i % 2 == 0 else b.MODES[::-1]:
                select(mode)
                out = model.generate(**inputs, generation_config=config)
                scores = out.scores[0][0, letters].tolist()
                token = out.sequences[0, -1].item()
                row[mode] = grade_choices(scores, token, letters, gold)
            print(json.dumps(row), file=target, flush=True)
            if (i + 1) % 50 == 0:
                print("KMMLU", i + 1, file=sys.stderr)


def exercises():
    """Eight deterministic instances per task, with computed JSON answers."""
    rng = random.Random(42)
    prefix = "설명과 코드 블록 없이 정수로만 이루어진 JSON 배열 하나로 답하세요.\n"
    for _ in range(8):
        values = rng.sample(range(10, 100), 9)
        threshold = rng.randint(25, 55)
        prompt = f"{values}에서 {threshold} 이상인 홀수를 골라 내림차순으로 나열하세요."
        expected = sorted((n for n in values if n >= threshold and n % 2), reverse=True)
        yield "filter", prefix + prompt, expected

        a, b1, size = rng.randint(17, 73), rng.randint(12, 43), rng.randint(9, 24)
        prompt = (
            f"구슬이 한 묶음에 {a}개씩 {b1}묶음 있습니다. 전부 풀어서 상자마다 "
            f"{size}개씩 채울 때 [가득 찬 상자 수, 남은 구슬 수]를 구하세요."
        )
        yield "packing", prefix + prompt, list(divmod(a * b1, size))

        numbers = rng.sample(range(1, 18), 6)
        prompt = (
            "다음 Python 코드가 출력할 배열을 구하세요.\n"
            f"v = {numbers}\ns = 0\nr = []\nfor n in v:\n"
            "    s = (s + n) % 11\n    r.append(s)\nprint(r)"
        )
        yield "trace", prefix + prompt, [sum(numbers[:i]) % 11 for i in range(1, 7)]

        scores = [rng.randrange(1, 6) for _ in range(8)]
        prompt = (
            f"작업 1번부터 8번까지의 점수가 차례로 {scores}입니다. 점수가 높은 순으로 "
            "작업 4개를 골라 작업 번호를 순서대로 쓰세요. 동점이면 번호가 작은 작업이 먼저입니다."
        )
        yield (
            "ranking",
            prefix + prompt,
            sorted(range(1, 9), key=lambda i: -scores[i - 1])[:4],
        )


def exact_array(text, expected):
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    return (
        isinstance(parsed, list)
        and all(type(x) is int for x in parsed)
        and parsed == expected
    )


@torch.inference_mode()
def checks(model, tokenizer, select, folder):
    with (folder / "checks.jsonl").open("w") as target:
        for i, (name, prompt, expected) in enumerate(exercises()):
            inputs = encode(tokenizer, prompt)
            row = {"task": name, "prompt": prompt, "expected": expected}
            for mode in b.MODES:
                select(mode)
                result = answer(model, tokenizer, inputs, 48)
                text = result["text"]
                row[mode] = {
                    "text": text,
                    "eos": result["eos"],
                    "correct": result["eos"] and exact_array(text, expected),
                }
            print(json.dumps(row, ensure_ascii=False), file=target, flush=True)
            if (i + 1) % 8 == 0:
                print("JSON", i + 1, file=sys.stderr)
