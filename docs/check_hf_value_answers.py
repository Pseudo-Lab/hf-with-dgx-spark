"""Compare long Korean answers under the two QSA value layouts."""

import argparse
import io
import json
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_row_answers as rows
from check_hf_row_answers import KEYS, SOURCES, check, ev, panels, pf

OUT = pf.OUT.with_name("hf-value-answers")
DRIVERS = (*rows.DRIVERS, Path(__file__).resolve())
POLICIES = ("auto", "values8")
OPTIONS = tuple("values8" if x == "auto" else x for x in rows.OPTIONS) + (
    "--prompt-rows",
    "128",
)


def policies(i):
    return POLICIES if rows.widths(i)[0] == 64 else POLICIES[::-1]


def qsa(n, policy):
    check(policy in POLICIES and type(n) is int and 0 < n <= 32768, "Bad QSA dispatch")
    if n <= 2048:
        return {}
    name = "attend_pairs" if n >= panels.PAIR_START else "attend_bands"
    return {name + ("8" if policy == "values8" else ""): 10}


@contextmanager
def path(runner, api, n, policy):
    import generate

    with (
        generate._prompt_projections(api, n, 128),
        runner.attention.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles=policy
        ) as hits,
    ):
        yield hits
    check(hits == qsa(n, policy), "Unexpected attention dispatch")


def startup(buf, d, runner):
    lines = [line for line in buf.getvalue().splitlines() if line.startswith("{")]
    check(len(lines) == 2, "Missing first-token CLI evidence")
    api = pf.setup(runner, io.StringIO(lines[0]), d)
    d["startup"] = []
    for line in lines:
        row = json.loads(line)
        d["startup"].append(
            {
                k: row[k]
                for k in (
                    "generated_ids",
                    "prompt_tokens",
                    "prompt_rows_requested",
                    "prompt_rows_layers",
                    "qsa_prompt_tiles_requested",
                )
            }
            | {"qsa": row["prefill_dispatch"]["qsa"]}
        )
    return api


def guard(d, anchor):
    check(len(d["startup"]) == 2, "Incomplete CLI proof")
    for row, key in zip(d["startup"], ("conv", "pp1"), strict=True):
        rows.guard(row, key, 128, anchor)
        check(
            row["qsa_prompt_tiles_requested"] == "values8"
            and row["qsa"] == qsa(pf.LENGTHS[key], "values8"),
            "Unexpected CLI tile",
        )


def exercise(runner, tok, buf, d, raw, ref, targets):
    import basalt_speed_run as base
    import record as r
    import torch

    i = d["index"]
    api = startup(buf, d, runner)
    order = rows.keys(i)
    items = {k: r.q.encode(tok, pf.kr.prompt(*pf.ANSWERS[k])).input_ids for k in order}
    d["inputs"] = {k: r.digest(x[0].tolist()) for k, x in items.items()}
    n = pf.LENGTHS["cut"]
    cut = torch.tensor([raw["pp1"][:n]], device=runner.device, dtype=torch.long)
    with path(runner, api, n, "values8") as launch:
        pf.first(runner, api, cut, n, "cut", d)
    d["cut_qsa"] = dict(launch)
    d["comparisons"] = []
    for k in order:
        x = items[k]
        n = x.size(1)
        check(n == pf.LENGTHS[k], "Invalid input")
        limit = pf.kr.MAXIMUM[pf.ANSWERS[k][1]]
        for policy in policies(i):
            with path(runner, api, n, policy) as seen, api.front.observe() as hits:
                gold = base.verify_generation(runner, x, limit)
            pf.answer(gold, k)
            if d["mode"] == "bf16":
                check(gold == targets[k], "Different BF16 result")
            names = dict(
                Counter(
                    t
                    for t in hits
                    if t.startswith(
                        ("exp_rows", "w3_rows", "exp_fused_long", "w3_fused_long")
                    )
                )
            )
            check(names == rows.launches(d["arm"], 128), "Missing expert projections")
            check(
                d["answer"].setdefault(k, gold) == gold,
                "Changed logits, token or cache",
            )
            d["comparisons"].append(
                {"key": k, "policy": policy, "qsa": dict(seen), "launches": names}
            )
            print(
                i, k, policy, "proof", ev.fingerprint(gold), file=sys.stderr, flush=True
            )
        for trial, seq in enumerate((policies(i), policies(i)[::-1])):
            for policy in seq:
                with path(runner, api, n, policy) as seen:
                    sample = base.time_generation(runner, x, d["answer"][k], limit)
                sample.update(key=k, trial=trial, policy=policy, qsa=dict(seen))
                d["complete"].append(sample)
                print(
                    i,
                    k,
                    policy,
                    trial,
                    sample["first_ns"],
                    sample["total_ns"],
                    file=sys.stderr,
                    flush=True,
                )


def trace(d, i, anchor):
    check(d["index"] == i and d["arm"] == anchor["arm"], "Wrong worker")
    guard(d, anchor)
    check(
        d["prompt"] == {"cut": anchor["prompt"]["cut"]}
        and d["events"] == {"cut": anchor["events"]["cut"]}
        and d["cut_qsa"] == qsa(pf.LENGTHS["cut"], "values8"),
        "Short path changed",
    )
    check(d["inputs"] == {k: pf.kr.PINS[k]["ids"] for k in KEYS}, "Changed inputs")
    gold = {k: anchor["answer"][k] for k in KEYS}
    check(d["answer"] == gold, "Changed scores, tokens or state")
    check(
        d["comparisons"]
        == [
            {
                "key": k,
                "policy": p,
                "qsa": qsa(pf.LENGTHS[k], p),
                "launches": rows.launches(d["arm"], 128),
            }
            for k in rows.keys(i)
            for p in policies(i)
        ],
        "Wrong dispatch",
    )
    plan = [
        (k, p, t)
        for k in rows.keys(i)
        for t, seq in enumerate((policies(i), policies(i)[::-1]))
        for p in seq
    ]
    check(len(plan) == len(d["complete"]), "Missing answer times")
    result = {}
    for row, (k, p, t) in zip(d["complete"], plan, strict=True):
        pf.timed(row, k, gold[k])
        check(
            row["policy"] == p
            and type(row["trial"]) is int
            and row["trial"] == t
            and row["qsa"] == qsa(pf.LENGTHS[k], p),
            "Unexpected launch or order",
        )
        result[k, p, t] = row
    return {
        "proof": ev.fingerprint(gold),
        "times": result,
        "tokens": {k: v["tokens"] for k, v in gold.items()},
        "cache": sum(
            ev.cache_size(v["cache"], pf.LENGTHS[k] + v["tokens"] - 1)
            for k, v in gold.items()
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
        options=OPTIONS,
        sources=SOURCES,
        cli_reference=anchor["prompt"],
    )
    return common, trace(d, i, anchor)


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
            options=OPTIONS,
            sources=SOURCES,
            extra_prompts=("pp1",),
        )
        return
    common = None
    records = {}
    for i in panels.INDICES:
        cur, records[i] = audit(ev.read(a.folder / pf.filename(i)), a.inputs, i, a.git)
        check(common is None or common == cur, "Different builds")
        common = cur
    result = {"order": list(POLICIES), **rows.compare(records, POLICIES)}
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    check(ev.read(path) == result, "Bad answer comparison")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
