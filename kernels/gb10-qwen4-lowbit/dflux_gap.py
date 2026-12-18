"""Attribute the DFlux decode-time difference to blocks and time per block."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import dflux_public_check as check
import evidence as ev
import expert_gap as peer
from dflux_chart import chart


def allocation(x, y):
    """Average the two substitution orders. Negative milliseconds save time."""
    a, b = x["rounds"], y["rounds"]
    u, v = x["ms_per_round"], y["ms_per_round"]
    ev.check(
        x["requests"] == y["requests"]
        and x["decode_tokens"] == y["decode_tokens"]
        and min(a, b, u, v) > 0,
        "Unmatched workload",
    )
    fewer = (b - a) * (v + u) / 2
    step = (v - u) * (b + a) / 2
    total = b * v - a * u
    ev.check(math.isclose(total, fewer + step, abs_tol=1e-6), "Changed decomposition")
    return {"blocks_ms": fewer, "step_ms": step, "total_ms": total}


def sensitivity(a, b):
    # Exchange all tags and repetitions of a prompt together. Descriptive:
    # timings from the same GPU and order need not be exchangeable.
    def groups(rows):
        return [math.fsum(x["total_ms"] for x in q) for q in peer.panel.prompts(rows)]

    gaps = [round((y - x) * 1e6) for x, y in zip(groups(a), groups(b), strict=True)]
    ev.check(len(gaps) == 12, "Need twelve prompt clusters")
    extreme = sum(
        abs(sum(s * x for s, x in zip(signs, gaps, strict=True))) >= abs(sum(gaps))
        for signs in product((-1, 1), repeat=len(gaps))
    )
    return {"ns_by_prompt": gaps, "extreme": extreme, "signs": 1 << len(gaps)}


def analyze(a, b, external):
    groups = {"mtp": a, "dflux": b, "hibana": external}
    pairs = peer.pairs(groups)
    ev.check(pairs["mtp/dflux"]["same_outputs_24"] == 24, "Different target outputs")
    details = {k: peer.gap.groups(v) for k, v in groups.items()}
    m, f, h = (details[k]["total"] for k in groups)
    goal = 1000 * f["tokens_per_round"] / h["decode"]
    return {
        "metrics": details,
        "ratios": pairs,
        "cost": allocation(m, f),
        "shuffle": sensitivity(a, b),
        "budget_ms": goal,
        "difference_ms": f["ms_per_round"] - goal,
    }


def collect(root, folder, git):
    data = ev.read(folder / "result.json")
    expected = check.verify(data, root, git)
    stock, _, prior = check.controls(root, False)
    groups = {"A": [], "B": []}
    for run in data["runs"]:
        k = run["arm"]
        for i, (t, r, src) in enumerate(
            zip(run["timed"], prior["proof"], stock["samples"], strict=True)
        ):
            row = check.trial.sample(t, r, src)
            work = check.counts(k, t["code"], data["free"][i] if k == "B" else None)
            row.update(rounds=work["blocks"], matched=work["accepted"])
            groups[k].append(row)
    ref = peer.gap.peer(root / "community/hibana-fast-12.json", stock)
    result = analyze(groups["A"], groups["B"], ref)
    for k, label in (("A", "mtp"), ("B", "dflux")):
        total = result["metrics"][label]["total"]
        pooled = expected[k]["pooled"]
        ev.check(
            math.isclose(total["decode"], pooled["decode"], rel_tol=1e-12)
            and math.isclose(total["all"], pooled["end_to_end"], rel_tol=1e-12)
            and 2 * expected["work"][k]["total"]["blocks"] == total["rounds"],
            "Mismatched totals",
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=check.OUT)
    p.add_argument("--inputs", type=Path, default=check.ROOT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    r = collect(a.inputs, a.folder, a.git)
    dest = a.folder / "gap.json"
    body = json.dumps(r, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        dest.write_bytes(body.encode())
    ev.check(dest.read_bytes() == body.encode(), "Changed speed comparison")
    svg = a.folder / "work.svg"
    image = chart(r)
    if a.write:
        svg.write_bytes(image.encode())
    ev.check(svg.read_bytes() == image.encode(), "Changed verification figure")
    print(r["cost"], r["shuffle"]["extreme"], r["budget_ms"])
