"""Reconstruct a small deterministic text workload using the llama-benchy 0.4.0 input procedure."""

from hashlib import sha256
from pathlib import Path

import evidence as ev

BOOK_URL = "https://www.gutenberg.org/files/1661/1661-0.txt"
BOOK_SHA = "b9c105a5c0cf9fcb37c7d0211658851ed56074519c9455d15e20f04c0c5a3174"
SAMPLES = 30
PP = 2048
TG = 128
WIDTH = 10
SEED = 741
EXPECTED = "b3baeba5154e9eb38a767d334e7feb40f80c7227280b6bf738e903a623513a5d"


def requests(tok, path):
    import numpy as np

    raw = Path(path).read_bytes()
    ev.check(
        sha256(raw).hexdigest() == BOOK_SHA, "Unexpected public-domain text snapshot"
    )
    # Model the corpus cache hit (UTF-8 with universal newlines).
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    book = tok.encode(
        text[text.index("*** START OF THE PROJECT GUTENBERG EBOOK") :],
        add_special_tokens=False,
    )

    def prompt(x):
        return tok.apply_chat_template(
            [{"role": "user", "content": x}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )["input_ids"]

    probe = "Warmup " * 10
    delta = len(prompt(probe)) - len(tok.encode(probe, add_special_tokens=False))
    length = PP - delta
    rng = np.random.RandomState(SEED)
    for _ in range(SAMPLES + WIDTH):
        offset = int(rng.randint(0, len(book) - length))
        piece = tok.decode(book[offset : offset + length], skip_special_tokens=False)
        tokens = prompt(piece)
        yield (
            tokens,
            {
                "offset": offset,
                "delta": delta,
                "n": len(tokens),
                "input": ev.fingerprint(tokens),
            },
        )
