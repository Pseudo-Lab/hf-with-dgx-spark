"""Independently check prompts, grading and continuations using the cached data."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

import accuracy
import evidence as ev
import grading
import summarize

q = accuracy.q


def prompt_sha(tok, prompt):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]
    return accuracy.digest(ids)


def check(tok, questions, tasks, quality, natural=None):
    codes = [tok.encode(k, add_special_tokens=False) for k in q.LETTERS]
    ev.check(codes == [[32], [33], [34], [35]], "Unexpected choice tokenization")
    for i, (ref, row) in enumerate(zip(questions, quality["kmmlu"], strict=True)):
        subject, idx, sha, gold = ref
        ev.check(
            (row["subject"], row["row"], row["ids_sha256"]) == (subject, idx, sha),
            "KMMLU prompt",
        )
        ev.check(row["correct"] is (row["token"] == gold), "KMMLU grade")
        if "scores" in row:
            option = q.LETTERS[max(range(4), key=row["scores"].__getitem__)]
            ev.check(
                row["choice"] == option and row["choice_correct"] is (option == gold),
                "Constrained grade",
            )
        if natural:
            y = natural["answers"][i]
            ev.check((subject, idx) == (y["subject"], y["row"]), "Continuation prompt")
            label = grading.leading(tok.decode(y["output"], skip_special_tokens=True))
            ev.check(
                y["letter"] == label and y["correct"] is (label == gold),
                "Continuation grade",
            )
    for (name, sha, expected), row in zip(tasks, quality["checks"], strict=True):
        ev.check((row["task"], row["ids_sha256"]) == (name, sha), "JSON prompt")
        value = tok.decode(row["output"], skip_special_tokens=True)
        ev.check(
            row["correct"] is (row["eos"] and q.exact_array(value, expected)),
            "JSON grade",
        )


def check_isolation(questions, data):
    import sensitivity

    ev.check(
        data["inputs"] == ev.fingerprint([sha for _, _, sha, _ in questions]),
        "Factorial inputs",
    )
    ev.check(set(data["variants"]) == set(map(str, range(64))), "Incomplete factorial")
    for v in data["variants"].values():
        sensitivity.scores(v)
        for i, (_, _, _, gold) in enumerate(questions):
            ev.check(
                (v["token_ids"][i] == ord(gold) - ord("A") + 32)
                == (v["correct"][i] == "1"),
                "Factorial first-token grade",
            )
            ev.check(
                (v["choices"][i] == gold) == (v["choice_correct"][i] == "1"),
                "Factorial choice grade",
            )


def regrade(root, files):
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    questions = [(s, i, prompt_sha(tok, p), g) for s, i, p, g in q.questions()]
    exercises = [(t, prompt_sha(tok, p), g) for t, p, g in q.exercises()]
    ev.check(len(questions) == 250 and len(exercises) == 32, "Missing grading data")
    for path in files:
        data = ev.read(path)
        if "variants" in data:
            check_isolation(questions, data)
            print(path.stem, "64 x 250 first-token and choice grades", flush=True)
            continue
        answers = path.with_name(path.stem + "-answers.json")
        natural = ev.read(answers) if answers.is_file() else None
        if "answers" in data["quality"]:
            natural = data["quality"]
        check(tok, questions, exercises, data["quality"], natural)
        print(
            path.stem,
            "282 prompts and grades",
            "+ 250 continuations" if natural else "",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("files", type=Path, nargs="*")
    a = parser.parse_args()
    files = a.files or [
        p for p in (ev.OUT / f"{name}.json" for name in summarize.ALL) if p.is_file()
    ]
    regrade(a.root, files)
