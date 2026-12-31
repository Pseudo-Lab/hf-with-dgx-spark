"""Validate public Basalt v0.7.2 prompts and score the structured response."""

import argparse
import hashlib
import json
from pathlib import Path

import basalt_reference as ref
import evidence as ev

FILES = {
    "conv": "d11820f93433545689cb29d964b924bb8dccae38ce3513ae07c8e33352705ca0",
    "prose": "0677b11b48ba92d4aedcfa19fb1b4cb33c20fb560b8e72f0fcd4a7e8a410521f",
    "struct": "e18d5aa0114ed9669ad552c7762a657b2e8dca2b2a87cd3715b60af1bd76350f",
    "prefill": "90c2ed956c20d970fc6086c668f510c1e4e51a301fcb9e2c29e1159bd7108252",
}
# Seed 741, libstdc++ mt19937_64 as in bench_main.cpp. Draws for the
# intervening 32K case are discarded (it exceeds our 32768-token cache).
NONCES = (
    (89852, 42057, 129781, 143922),
    (78997, 95817, 55213, 62781),
    (121792, 24359, 30457, 51474),
)
PROMPTS = ("conv", "struct", "prose")
PREFILL = ("pp1", "pp2", "pp3")
CASES = PROMPTS + PREFILL
LENGTHS = dict(zip(CASES, (38, 98, 19, 16676, 16676, 16676), strict=True))
LIMITS = dict(zip(CASES, (1200, 8192, 1200, 32, 32, 32), strict=True))


def tokens(folder):
    rows = {}
    for name, sha in FILES.items():
        data = (folder / (name + ".ids")).read_bytes()
        ev.check(hashlib.sha256(data).hexdigest() == sha, "Changed fixture " + name)
        lines = [
            [int(x) for x in line.split(",")]
            for line in data.decode().strip().splitlines()
        ]
        if name == "prefill":
            pre, body, post = lines
            ev.check(list(map(len, lines)) == [6, 16647, 19], "Unexpected prompt parts")
            for alias, nonce in zip(PREFILL, NONCES, strict=True):
                rows[alias] = pre + list(nonce) + body + post
        else:
            (rows[name],) = lines
    ev.check(
        all(
            len(rows[k]) == LENGTHS[k] and all(0 <= t < ev.V for t in rows[k])
            for k in CASES
        ),
        "Unexpected token IDs or lengths",
    )
    return {k: rows[k] for k in CASES}


def manifest(rows):
    return {
        "source": ref.SOURCE,
        "revision": ref.COMMIT,
        "files": FILES,
        "lengths": LENGTHS,
        "limits": LIMITS,
        "nonces": [list(n) for n in NONCES],
        "sha256": {k: ev.fingerprint(v) for k, v in rows.items()},
    }


def structured(text):
    """Count whole objects even if a reply ended at the token limit.

    The rubric is used only on a completed response. It never supplies
    proposals, logits, IDs or partial answers to the decoder.
    """
    decoder = json.JSONDecoder(object_pairs_hook=tuple)
    s = text.strip()
    n = 0
    good = 0
    closed = False
    if s.startswith("["):
        s = s[1:].lstrip()
        closed = s == "]"
        while s and not closed:
            try:
                obj, end = decoder.raw_decode(s)
            except (ValueError, RecursionError):
                break
            if type(obj) is not tuple:
                break
            n += 1
            expected = (
                ("id", n),
                ("name", "item_" + str(n)),
                ("category", ("alpha", "beta", "gamma", "delta")[(n - 1) % 4]),
                ("value", n * 7),
                ("active", not n % 2),
                ("tags", ["t1", "t2"]),
            )
            good += int(
                obj == expected
                and all(
                    type(a) == type(b)
                    for (_, a), (_, b) in zip(obj, expected, strict=True)
                )
            )
            s = s[end:].lstrip()
            if s == "]":
                closed = True
                break
            if not s.startswith(","):
                break
            s = s[1:].lstrip()
    return {
        "objects": n,
        "matching": good,
        "closed": closed,
        "complete": closed and n == good == 200,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(manifest(tokens(p.parse_args().folder)), sort_keys=True))
