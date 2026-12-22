"""Exercise generate.py --spark on a pinned request and retain only aggregate evidence."""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import accuracy
import basalt_speed_check
import generate
import record as r
import retrieval_check
import search_check
import spark_profile_check as check
import study
from spark_profile_check import ev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "fixtures", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=check.PINNED)
    p.add_argument("--cached", type=Path)
    p.add_argument("--linked-shared", action="store_true")
    a = p.parse_args()
    if a.linked_shared and a.mode != "w3":
        p.error("--linked-shared requires w3")
    run(a)


def run(a, *, round_id=None, extra=(), trace=None, sources=check.SOURCES):
    shared = getattr(a, "linked_shared", False)
    mode = "w3-shared" if shared else a.mode
    r.setup()
    ref = check.gold(a.inputs, mode)
    content = (a.fixtures / "struct.ids").read_text()
    ids = generate.parse_prompt_ids(content, 32768)
    ev.check(
        len(ids) == 98
        and ids == list(basalt_speed_check.bench.tokens(a.fixtures)["struct"]),
        "Different JSON request",
    )
    cache = study.file_hash(a.cached) if a.cached else None
    ev.check(
        cache == ref.get("source"), "Use the original checkpoint or the stated W3 cache"
    )
    suffix = "" if round_id is None else f"-{round_id}"
    dst = a.folder / (mode + suffix + ".json")
    pending = dst.with_suffix(".pending")
    a.folder.mkdir(parents=True, exist_ok=True)
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh output")
    d = r.environment([retrieval_check.source(n) for n in sorted(sources)])
    d.update(
        mode=mode,
        reference=ref["verified"],
        cache=cache,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    output = io.StringIO()
    sys.argv = [
        "generate.py",
        str(a.root),
        "--spark",
        a.mode,
        *(["--linked-shared"] if shared else []),
        *(["--cached", str(a.cached)] if a.cached else []),
        *extra,
        "--prompt-ids",
        "--jsonl",
        "--max-new-tokens",
        "8192",
        content,
    ]
    with contextlib.redirect_stdout(output):
        if trace is None:
            generate.main()
        else:
            d.update(trace(generate, round_id))
    (row,) = [
        json.loads(x) for x in output.getvalue().splitlines() if x.startswith("{")
    ]
    d.update(
        args={k: row[k] for k in check.expected(ref, mode)},
        tokens=len(row["generated_ids"]),
        output=accuracy.digest(row["generated_ids"]),
    )
    d.update({k: row[k] for k in ("total_seconds", "ttft_seconds", "decode_tok_s")})
    if round_id is not None or "--reuse-preflight" in extra:
        ev.check(
            row.get("reuse_preflight", False) is ("--reuse-preflight" in extra),
            "Wrong preflight option",
        )
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(ev.read(pending), a.inputs, mode, True, sources=sources)
    pending.rename(dst)


if __name__ == "__main__":
    main()
