"""Bind the release corpus to text, tokenizer IDs and exact request bytes."""

import json

import evidence as ev
import localai_check as peer
from localai_loopback import Burst

TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
META = "a911aad5ef1912e78806dd5f0d9cc06f770d9b6d5d1eeb796cc4d8d41ab17895"
LIMIT = 128


def encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    ev.tokens(ids, len(ids))
    return ids


def materialize(path, folder, release):
    from tokenizers import Tokenizer

    ev.check(peer.sha(path.read_bytes()) == TOKENIZER, "Unmatched tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    peer.audit(release)
    work = {}
    meta = {}
    for cell in peer.CELLS:
        width, length = cell[:2]
        for rep in range(4):
            name = peer.name(width, length, rep)
            raw = (folder / name).read_bytes()
            expected = release["workloads"][name]
            ev.check(peer.sha(raw) == expected, "Changed file " + name)
            requests = [json.loads(x) for x in raw.splitlines()]
            ev.check(len(requests) == width, "Missing raw input")
            work[name] = []
            meta[name] = []
            for i, q in enumerate(requests):
                text = q["prompt"]
                ids = encode(tokenizer, text)
                ev.check(
                    q
                    == {
                        "prompt": text,
                        "id": i,
                        "t": 0,
                        "max_tokens": LIMIT,
                        "kind": "compact",
                    }
                    and len(ids) == length
                    and tokenizer.encode(text).ids == ids,
                    "Wrong prompt or implicit special token",
                )
                work[name].append((text, ids))
                meta[name].append(
                    {
                        "text": peer.sha(text.encode()),
                        "ids": ev.fingerprint(ids),
                        "count": len(ids),
                        "wire": peer.sha(Burst.payload(text, LIMIT)),
                    }
                )
    verify(meta)
    return work, meta


def verify(meta):
    ev.check(ev.fingerprint(meta) == META, "Changed raw prompt/token/payload identity")
    ev.check(
        set(meta) == peer.file_hashes()
        and sum(map(len, meta.values())) == 60
        and len({x["ids"] for rows in meta.values() for x in rows}) == 44,
        "Expected 20 files, 60 prompts and 44 unique inputs",
    )
