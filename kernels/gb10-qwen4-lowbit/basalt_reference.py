"""Pin the public Qwen4 assistant rows and validate the token alignment."""

import argparse
import hashlib
import json
from pathlib import Path

import evidence as ev

DATASET = "jesdga/basalt-quality-v2"
REVISION = "0213ca223ffee2d55c5059f597eb51868a8d8585"
PREFIX = "qwen4-35b-a3b"
CORPUS = "corpus.jsonl"
REFERENCE = "ref_qwen4_35b_assistant.safetensors"
FILES = {
    CORPUS: "73ceaac264cee79a0b05b508000210d97bde7c4d83907ce7bb6855e1b9d42b38",
    REFERENCE: "6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957",
}
MEASURED = "Maniekang/dgx-spark-qwen4-35b-basalt-bench"
MEASUREMENT = "e3d5d2b2469e3adc6630a9978a3bb1553df9b1d2"
SOURCE = "jesdga95/basalt"
COMMIT = "c696074aa19b348df8efcdf2ce5da31f3a61293e"
LIMIT = 5120
META = {
    "dataset": DATASET,
    "revision": REVISION,
    "folder": PREFIX,
    "files": FILES,
    "role": 1,
    "max_context": LIMIT,
    "top_k": 256,
    "conversations": 410,
    "excluded": 7,
    "tokens": 264336,
    "answers": 201448,
    "entries": 24002986,
    "rows": 417,
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(root):
    import numpy as np
    from safetensors import safe_open

    path = root / PREFIX
    for name, digest in FILES.items():
        ev.check(sha(path / name) == digest, "Changed public file " + name)
    with safe_open(path / REFERENCE, framework="np") as f:
        ref = {k: f.get_tensor(k) for k in sorted(f.keys())}
    with (path / CORPUS).open() as f:
        docs = [json.loads(line) for line in f]
    tokens, offsets, starts = (ref[k] for k in ("tokens", "conv_off", "row_off"))
    lengths = np.diff(starts)
    ids = ref["topk_ids"]
    lp = ref["topk_lp"]
    ev.check(
        len(tokens) == 409890
        and len(docs) == 417
        and len(offsets) == 418
        and offsets[0] == 0
        and offsets[-1] == len(tokens)
        and starts[0] == 0
        and starts[-1] == len(ids) == len(lp) == 24474033
        and lengths.min() == 0
        and lengths.max() == 256
        and 0 <= ids.min() <= ids.max() < ev.V
        and np.isfinite(lp).all()
        and 0 <= tokens.min() <= tokens.max() < ev.V,
        "Malformed token or reference tensor",
    )
    entries = []
    for i, (doc, lo, hi) in enumerate(
        zip(docs, offsets[:-1], offsets[1:], strict=True)
    ):
        ev.check(
            np.array_equal(doc["ids"], tokens[lo:hi]) and lengths[hi - 1] == 0,
            "Conversation boundary changed",
        )
        # Row j predicts token j+1. Each conversation restarts at
        # position zero, and prompt rows never enter the score.
        which = np.flatnonzero(lengths[lo:hi] > 0) + lo
        ev.check(
            len(which) > 0
            and np.array_equal(
                which, np.flatnonzero(ref["roles"][lo + 1 : hi] == 1) + lo
            ),
            "Assistant labels do not match the next-token rows",
        )
        if hi - lo > LIMIT:
            continue
        rows = starts[which]
        lens = lengths[which]
        at = np.repeat(np.arange(len(rows)), lens)
        flat = np.arange(starts[lo], starts[hi])
        matches = ids[flat] == tokens[which[at] + 1]
        targets = np.add.reduceat(matches.astype(np.int32), rows - starts[lo])
        ev.check((targets <= 1).all(), "Duplicate target token")
        meta = {
            "index": i,
            "tokens": int(hi - lo),
            "answers": len(which),
            "entries": len(flat),
            "targets": int(matches.sum()),
            "reference_nll": float(-lp[flat[matches]].astype(np.float64).sum()),
            "input": ev.fingerprint(doc["ids"]),
        }
        entries.append((meta, int(lo), which, at))
    ev.check(
        len(entries) == 410
        and max(v[0]["tokens"] for v in entries) == 1570
        and all(
            sum(v[0][k] for v in entries) == META[k]
            for k in ("tokens", "answers", "entries")
        ),
        "Changed context filter",
    )
    return ref, entries


def manifest(rows):
    return {
        "inputs": META,
        "ledger": ev.fingerprint(rows),
        "targets": sum(r["targets"] for r in rows),
        "reference_nll": sum(r["reference_nll"] for r in rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("public", type=Path)
    args = p.parse_args()
    _, entries = load(args.public)
    print(json.dumps(manifest([e[0] for e in entries]), sort_keys=True))
