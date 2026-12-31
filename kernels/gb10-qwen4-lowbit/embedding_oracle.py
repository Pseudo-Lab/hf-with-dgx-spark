"""Independent CPU encoder for the two lossless GB10 row formats.

Only write byte counts, exception statistics and hashes. No GPU, model
imports, tokenizer, calibration data, generated text or raw codes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TOKEN = "model.language_model.embed_tokens.weight"
SCALE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.scale"


class Stream:
    def __init__(self, *names):
        self.size = {k: 0 for k in names}
        self.hash = {k: hashlib.sha256() for k in names}

    def add(self, name, buf):
        data = memoryview(np.ascontiguousarray(buf)).cast("B")
        self.hash[name].update(data)
        self.size[name] += len(data)

    def finish(self, **counts):
        return dict(
            bytes=self.size,
            sha256={k: h.hexdigest() for k, h in self.hash.items()},
            **counts,
        )


def scatter(stream, where, value):
    # Multiple 3-bit codes can write the same byte. Accumulate all bits.
    z = value.astype(np.uint16) << (where % 8).astype(np.uint16)
    np.bitwise_or.at(stream, where // 8, z.astype(np.uint8))
    np.bitwise_or.at(stream, where // 8 + 1, (z >> 8).astype(np.uint8))


def token_bits(words):
    s = Stream("weight", "tags", "offsets", "tail")
    s.add("offsets", np.zeros(1, "<u4"))
    tail = secondary = literals = 0
    for base in range(0, len(words), 512):
        data = words[base : base + 512].reshape(-1, 32, 4)
        s.add("weight", ((data & 127) | ((data >> 8) & 128)).astype("u1"))
        exp = (data >> 7) & 255
        primary = np.where((exp >= 119) & (exp <= 121), exp - 119, 3)
        s.add(
            "tags", np.sum(primary << np.array([0, 2, 4, 6], dtype="u2"), 2, dtype="u1")
        )
        e = exp.transpose(0, 2, 1).reshape(-1, 128)
        miss = (e < 119) | (e > 121)
        literal = (e < 113) | (e > 122)
        n = miss.sum(1)
        m = literal.sum(1)
        secondary += int(n.sum())
        literals += int(m.sum())
        ends = np.cumsum((n * 3 + m * 8 + 7) // 8)
        s.add("offsets", (ends + tail).astype("<u4"))
        offsets = np.r_[0, ends[:-1]] * 8
        tape = np.zeros(int(ends[-1]) + 1, dtype="u1")
        for mask, count, width, start in (
            (miss, n, 3, offsets),
            (literal, m, 8, offsets + n * 3),
        ):
            r, c = np.nonzero(mask)
            col = np.arange(len(r)) - (np.cumsum(count) - count)[r]
            a = e[r, c]
            if width == 3:
                a = np.where(a == 122, 6, np.where(literal[r, c], 7, a - 113))
            scatter(tape, start[r] + width * col, a)
        s.add("tail", tape[:-1])
        tail += len(tape) - 1
    s.add("tail", np.zeros((-tail) % 4 + 4, dtype="u1"))
    return s.finish(secondary=secondary, literals=literals, tail=tail)


def scale_bits(words):
    s = Stream("codes", "offsets", "literals")
    s.add("offsets", np.zeros(1, "<u4"))
    large = misses = total = 0
    for base in range(0, len(words), 2**20):
        data = words[base : base + 2**20].reshape(-1, 512)
        mag = data & 32767
        miss = (mag < 12726) | (mag >= 13734)
        n = miss.sum(1)
        dense = n > 32
        large += int(dense.sum())
        misses += int(n.sum())
        keep = miss | dense[:, None]
        side = data[keep].astype("<u2")
        s.add("literals", side)
        s.add("offsets", (total + np.cumsum(keep.sum(1))).astype("<u4"))
        total += len(side)
        q = (mag - 12726) * 2 + (data >> 15)
        r, c = np.nonzero(miss)
        q[r, c] = 2016 + np.arange(len(r)) - (np.cumsum(n) - n)[r]
        q[dense] = 2016
        q = q.reshape(-1, 32)
        blocks = np.empty((len(q), 44), "u1")
        blocks[:, :32] = q
        for i in range(3):
            blocks[:, 32 + 4 * i : 36 + 4 * i] = np.packbits(
                (q >> (8 + i)) & 1, axis=1, bitorder="little"
            )
        s.add("codes", blocks)
    if not total:
        s.add("literals", np.zeros(1, "<u2"))
    return s.finish(overflow=large, misses=misses, raw=total)


def encode(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        x = f.get_tensor(TOKEN)
        y = f.get_tensor(SCALE)
        import torch

        if (
            x.shape != (248320, 2048)
            or y.shape != (160003584,)
            or x.dtype != torch.bfloat16
            or y.dtype != torch.float16
        ):
            raise ValueError("Unexpected Qwen4 weight signatures")
        return {
            "tokens": token_bits(x.view(torch.int16).numpy().view("<u2")),
            "grams": scale_bits(y.view(torch.int16).numpy().view("<u2")),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = encode(a.cache)
    if a.write:
        with a.output.open("x") as stream:
            stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if result != json.loads(a.output.read_text()):
        raise ValueError("CPU reference mismatch")
    print("Both CPU streams verified.")
