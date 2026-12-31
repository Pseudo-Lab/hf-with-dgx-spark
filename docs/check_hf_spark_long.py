"""Exercise the long Spark preset through generate.main and verify all scores separately."""

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_value_answers as answers
from check_hf_value_answers import check, ev, panels, pf

OUT = pf.OUT.with_name("hf-spark-long")
KEYS = tuple(k for k in pf.ANSWERS if k.endswith("-table"))
DRIVERS = (*answers.DRIVERS, Path(__file__).resolve())
SOURCES = answers.SOURCES | {"src/prompt_heads.rs"}
LIMIT = 512


def layout(i):
    check(type(i) is int and i in panels.INDICES, "Wrong long prompt worker")
    return "panels64" if i in (4, 7) else None


def configuration(i):
    mode, arm, _ = pf.config(i)
    method = layout(i)
    flags = ["--spark-long", "w3" if arm == "w3" else "bf16"]
    if method:
        flags += ["--prompt-head-tiles", method]
    return mode, arm, flags


def prompts(a):
    import record as r
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    ids = []
    for k in KEYS:
        row = r.q.encode(tok, pf.kr.prompt(*pf.ANSWERS[k])).input_ids[0].tolist()
        check(
            len(row) == pf.LENGTHS[k] and r.digest(row) == pf.kr.PINS[k]["ids"],
            "Wrong CLI token sequence",
        )
        ids.append(row)
    return ids


def mixer(k, i):
    n = pf.LENGTHS[k]
    label = "prompt_mix32" if n > 2048 else "prompt_mix64"
    calls = {label: 81}
    if n > 6144:
        calls["heads_probes"] = 1
        calls["prompt_heads_panels64" if layout(i) else "prompt_heads"] = 80
        if layout(i) and k == "16384-table":
            calls["heads_panel_copies"] = 80
    return calls


def extract(row, k):
    ids = row["generated_ids"]
    check(
        len(ids) == LIMIT and all(type(x) is int and 0 <= x < ev.V for x in ids),
        "Damaged output sequence",
    )
    r = {
        f: row[f]
        for f in (
            "prompt_ids",
            "prompt_tokens",
            "eos",
            "prompt_rows_requested",
            "prompt_rows_layers",
            "qsa_prompt_tiles_requested",
            "delta_head_order_requested",
            "delta_panels_requested",
            "prefill_dispatch",
        )
    }
    return r | {
        "key": k,
        "layout": row.get("prompt_head_tiles_requested"),
        "first": ids[0],
        "tokens": len(ids),
        "output": ev.fingerprint(ids),
    }


def exercise(runner, tok, buf, d, raw, ref, targets):
    import basalt_speed_run as base
    import generate
    import record as r

    lines = [line for line in buf.getvalue().splitlines() if line.startswith("{")]
    check(len(lines) == len(KEYS), "Missing complete CLI response")
    api = pf.setup(runner, io.StringIO(lines[0]), d)
    d["requests"] = [
        extract(json.loads(line), k) for line, k in zip(lines, KEYS, strict=True)
    ]
    # The common environment check uses just the first ID. Store the
    # full token digest under each request without exporting response text.
    d["cli"]["generated_ids"] = d["cli"]["generated_ids"][:1]
    d["inputs"] = {}
    for k, (cap, name) in pf.ANSWERS.items():
        x = r.q.encode(tok, pf.kr.prompt(cap, name)).input_ids
        d["inputs"][k] = r.digest(x[0].tolist())
        with generate._prompt_projections(api, x.size(1), 128):
            proof = base.verify_generation(runner, x, pf.kr.MAXIMUM[name])
        pf.answer(proof, k)
        if d["mode"] == "bf16":
            check(proof == targets[k], "Changed native BF16 answer")
        d["answer"][k] = proof
        print(
            d["index"],
            k,
            proof["tokens"],
            ev.fingerprint(proof),
            file=sys.stderr,
            flush=True,
        )


def trace(d, i, anchor):
    check(
        d["index"] == i
        and d["arm"] == anchor["arm"]
        and d["inputs"] == {k: pf.kr.PINS[k]["ids"] for k in pf.ANSWERS},
        "Wrong model or input",
    )
    check(d["answer"] == anchor["answer"], "Changed complete answer, logits or cache")
    check(len(d["requests"]) == len(KEYS), "Wrong CLI request count")
    for r, k in zip(d["requests"], KEYS, strict=True):
        n = pf.LENGTHS[k]
        a = anchor["answer"][k]
        check(
            r["key"] == k
            and r["prompt_ids"] is True
            and r["prompt_tokens"] == n
            and r["first"] == anchor["prompt"][k]["id"]
            and r["tokens"] == a["tokens"] == LIMIT
            and r["eos"] == a["eos"]
            and r["output"] == a["output"],
            "Different CLI answer",
        )
        check(
            r["layout"] == layout(i)
            and r["qsa_prompt_tiles_requested"] == "values8"
            and r["prompt_rows_requested"] == 128
            and r["prompt_rows_layers"] == (40 if n >= 8192 else 0)
            and r["delta_head_order_requested"] is True
            and r["delta_panels_requested"] is True,
            "Incorrect preset",
        )
        dispatch = r["prefill_dispatch"]
        check(
            dispatch["qsa"] == answers.qsa(n, "values8")
            and dispatch["mixer"] == mixer(k, i)
            and dispatch["scan"] == {"delta_scan_heads": 30}
            and dispatch["fusion"] == {"fused_delta_panels": 30},
            "Different prefill dispatch",
        )
    check(
        d["cli"]["prefill_dispatch"] == d["requests"][0]["prefill_dispatch"],
        "Different startup record",
    )
    tokens = sum(v["tokens"] for v in d["answer"].values())
    return {
        "verified": d["verified"],
        "layout": layout(i),
        "proof": ev.fingerprint(d["answer"]),
        "cli_tokens": sum(r["tokens"] for r in d["requests"]),
        "tokens": tokens,
        "logits": tokens * ev.V,
        "cache": sum(
            ev.cache_size(v["cache"], pf.LENGTHS[k] + v["tokens"] - 1)
            for k, v in d["answer"].items()
        ),
    }


def audit(d, inputs, i, git):
    anchor = ev.read(inputs / "hf-prefill" / pf.filename(i))
    pf.audit(anchor, inputs, i, git)
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        configuration=configuration,
        sources=SOURCES,
        cli_reference=anchor["prompt"],
        cli_key=KEYS[0],
    )
    return common, trace(d, i, anchor)


def compare(records):
    check(set(records) == set(panels.INDICES), "Incomplete trials")
    for i, j in ((0, 7), (3, 4)):
        check(records[i]["proof"] == records[j]["proof"], "Different per-layout result")
    return {pf.filename(i): records[i] for i in panels.INDICES}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", choices=panels.INDICES, type=int)
    for key in ("root", "fixtures", "cached"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.measure is not None:
        check(a.git and a.root and a.fixtures and not a.write, "Missing pinned inputs")
        pf.measure(
            a,
            probe=exercise,
            validate=audit,
            drivers=DRIVERS,
            configuration=configuration,
            sources=SOURCES,
            prompt_factory=prompts,
            generate_tokens=LIMIT,
        )
        return
    common = None
    records = {}
    for i in panels.INDICES:
        cur, records[i] = audit(ev.read(a.folder / pf.filename(i)), a.inputs, i, a.git)
        check(common is None or common == cur, "Different builds")
        common = cur
    result = compare(records)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    check(ev.read(path) == result, "Bad answer comparison")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
