"""Pair long Korean answers with and without 128-row expert projections."""

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_hf_cold import OPTIONS, ev, panels, pf

check = ev.check
OUT = pf.OUT.with_name("hf-row-answers")
SOURCES = pf.SOURCES | {
    "src/row_batch.rs",
    "basalt_speed_run.py",
    "spark_profile.py",
    "generate.py",
}
DRIVERS = (
    *panels.DRIVERS,
    Path(__file__).resolve(),
    Path(__file__).with_name("check_hf_cold.py"),
)
KEYS = tuple(k for k in pf.ANSWERS if pf.LENGTHS[k] >= 8192)


def widths(i):
    check(type(i) is int and i in panels.INDICES, "Bad worker")
    return (64, 128) if i in (0, 3) else (128, 64)


def options(i):
    return (*OPTIONS, "--prompt-rows", "128" if widths(i)[0] == 64 else "96")


def keys(i):
    return KEYS if widths(i)[0] == 64 else KEYS[::-1]


def launches(arm, w):
    check(
        type(w) is int and w in (64, 96, 128) and arm in ("staged", "w3"),
        "Unexpected expert paths",
    )
    name = "exp" if arm == "staged" else "w3"
    path = "fused_long" if w == 64 else f"rows{w}"
    return {f"{name}_{path}_{side}": 40 for side in ("up", "down")}


def guard(row, key, w, anchor):
    check(
        row["prompt_tokens"] == pf.LENGTHS[key]
        and row["prompt_rows_requested"] == w
        and row["prompt_rows_layers"] == (0 if key == "conv" else 40)
        and row["generated_ids"] == [anchor["prompt"][key]["id"]],
        "Wrong CLI prompt output or row policy",
    )


def exercise(runner, tok, buf, d, raw, ref, targets):
    import basalt_speed_run as base
    import generate
    import record as r
    import torch

    i = d["index"]
    lines = [line for line in buf.getvalue().splitlines() if line.startswith("{")]
    check(len(lines) == 2, "Missing CLI evidence")
    api = pf.setup(runner, io.StringIO(lines[0]), d)
    d["startup"] = [
        {
            k: v
            for k, v in json.loads(line).items()
            if k
            in (
                "generated_ids",
                "prompt_tokens",
                "prompt_rows_requested",
                "prompt_rows_layers",
            )
        }
        for line in lines
    ]
    order = keys(i)
    items = {k: r.q.encode(tok, pf.kr.prompt(*pf.ANSWERS[k])).input_ids for k in order}
    d["inputs"] = {k: r.digest(x[0].tolist()) for k, x in items.items()}
    cut = torch.tensor(
        [raw["pp1"][: pf.LENGTHS["cut"]]], device=runner.device, dtype=torch.long
    )
    with generate._prompt_projections(api, cut.size(1), 128):
        pf.first(runner, api, cut, pf.LENGTHS["cut"], "cut", d)
    d["comparisons"] = []
    for k in order:
        x = items[k]
        n = x.size(1)
        limit = pf.kr.MAXIMUM[pf.ANSWERS[k][1]]
        check(n == pf.LENGTHS[k], "Changed length")
        for w in widths(i):
            with generate._prompt_projections(api, n, w):
                with api.front.observe() as hits:
                    gold = base.verify_generation(runner, x, limit)
                pf.answer(gold, k)
                if d["mode"] == "bf16":
                    check(gold == targets[k], "Different native BF16 scores")
                names = dict(
                    Counter(
                        t
                        for t in hits
                        if t.startswith(
                            ("exp_rows", "w3_rows", "exp_fused_long", "w3_fused_long")
                        )
                    )
                )
                check(names == launches(d["arm"], w), "Incomplete projection trace")
                check(
                    d["answer"].setdefault(k, gold) == gold, "Different score or cache"
                )
                d["comparisons"].append({"key": k, "width": w, "launches": names})
                print(
                    i, k, w, "proof", ev.fingerprint(gold), file=sys.stderr, flush=True
                )
        for trial, seq in enumerate((widths(i), widths(i)[::-1])):
            for w in seq:
                with generate._prompt_projections(api, n, w):
                    sample = base.time_generation(runner, x, d["answer"][k], limit)
                sample.update(key=k, width=w, trial=trial)
                d["complete"].append(sample)
                print(
                    i,
                    k,
                    w,
                    trial,
                    sample["first_ns"],
                    sample["total_ns"],
                    file=sys.stderr,
                    flush=True,
                )


def trace(d, i, anchor):
    check(d["index"] == i and d["arm"] == anchor["arm"], "Different execution")
    cli = d["startup"]
    check(len(cli) == 2, "Missing CLI result")
    for row, key in zip(cli, ("conv", "pp1"), strict=True):
        guard(row, key, int(options(i)[-1]), anchor)
    check(
        d["prompt"] == {"cut": anchor["prompt"]["cut"]}
        and d["events"] == {"cut": anchor["events"]["cut"]},
        "Changed short path",
    )
    check(d["inputs"] == {k: pf.kr.PINS[k]["ids"] for k in KEYS}, "Changed prompt IDs")
    gold = {k: anchor["answer"][k] for k in KEYS}
    check(d["answer"] == gold, "Changed answer logits, tokens or cache")
    check(
        d["comparisons"]
        == [
            {"key": k, "width": w, "launches": launches(d["arm"], w)}
            for k in keys(i)
            for w in widths(i)
        ],
        "Wrong experts",
    )
    plan = [
        (k, w, t)
        for k in keys(i)
        for t, seq in enumerate((widths(i), widths(i)[::-1]))
        for w in seq
    ]
    check(len(plan) == len(d["complete"]), "Incomplete timings")
    result = {}
    for row, (key, width, trial) in zip(d["complete"], plan, strict=True):
        pf.timed(row, key, gold[key])
        check(
            row["width"] == width
            and type(row["trial"]) is int
            and row["trial"] == trial,
            "Different trial",
        )
        result[key, width, trial] = row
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
        options=options(i),
        sources=SOURCES,
        cli_reference=anchor["prompt"],
    )
    return common, trace(d, i, anchor)


def stage(records, subset, policies=(64, 128)):
    result = {}
    for field in ("first_ns", "total_ns"):
        pairs = [
            [worker["times"][k, w, t][field] for w in policies]
            for worker in records
            for k in subset
            for t in (0, 1)
        ]
        sums = [sum(v) for v in zip(*pairs, strict=True)]
        result[field[:-3]] = {
            "ns": sums,
            "pairs": len(pairs),
            "wins": sum(x > y for x, y in pairs),
            "ratio": sums[0] / sums[1],
            "mean_ms": [x / len(pairs) / 1e6 for x in sums],
        }
    served = sum(records[0]["tokens"][k] for k in subset) * 2 * len(records)
    result["answer_tps"] = [served * 1e9 / x for x in result["total"]["ns"]]
    return result


def compare(records, policies=(64, 128)):
    check(set(records) == set(panels.INDICES), "Missing answer workers")
    out = {}
    for name, indices in (("bf16", (3, 4)), ("w3", (0, 7))):
        a, b = group = [records[i] for i in indices]
        meta = {k: a[k] for k in ("tokens", "proof", "cache")}
        check(meta == {k: b[k] for k in meta}, "Different audit results")
        out[name] = meta | {
            "logits": sum(a["tokens"].values()) * ev.V,
            "all": stage(group, KEYS, policies),
            "answers": {k: stage(group, [k], policies) for k in KEYS},
        }
    return out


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
            options=options(a.measure),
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
