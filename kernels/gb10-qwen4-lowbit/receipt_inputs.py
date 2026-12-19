"""Bind public prompts to our pinned Qwen4 high-effort template and request bytes."""

import hashlib
import json
from pathlib import Path

import localai_inputs
import receipt_source as src
import spark_loopback
from receipt_source import ev

PIN = "1de9c40b7dd1704b23daf563b4f7c5ee5b1e425eeccde01ae8679c155c061334"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def generate_ids(tok, text):
    user = {"role": "user", "content": text}
    ids = tok.apply_chat_template(
        [user],
        enable_thinking=True,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]
    if ids and isinstance(ids[0], list):
        ev.check(len(ids) == 1, "Expected one prompt")
        ids = ids[0]
    ev.tokens(ids, len(ids))
    return ids


def manifest(external, tok, path):
    with path.open("rb") as f:
        ev.check(
            hashlib.file_digest(f, "sha256").hexdigest() == localai_inputs.TOKENIZER,
            "Different tokenizer",
        )
    texts = src.prompts(external)
    meta = []
    for k, text, n in zip(src.IDS, texts, src.SIZES[:3], strict=True):
        ids = generate_ids(tok, text)
        ev.check(
            len(ids) == n and ids[-1] == 248068,
            "Expected the original prompt lengths and open thinking token",
        )
        meta.append(
            {
                "name": k,
                "count": n,
                "text": digest(text.encode()),
                "client": digest(spark_loopback.body(text, 128)),
                "ids": ev.fingerprint(ids),
            }
        )
    return texts, meta


if __name__ == "__main__":
    import sys

    from transformers import AutoTokenizer

    root = Path(sys.argv[1]) / "tokenizer-compat"
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    _, m = manifest(Path(sys.argv[2]), tok, root / "tokenizer.json")
    print(ev.fingerprint(m))
    print(json.dumps(m))
    ev.check(ev.fingerprint(m) == PIN, "Expected pinned inputs")
