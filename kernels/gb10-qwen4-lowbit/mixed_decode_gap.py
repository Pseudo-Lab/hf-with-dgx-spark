"""Compare mixed decode paths with the original single-pass Hibana fast W3 run.

The same input can lead to different answers on different weights. Report
actual blocks and a time budget at *unchanged* accepted tokens per block.
"""

import argparse
import json
import math
from pathlib import Path

import evidence as ev
import expert_gap as external
import mixed_decode_check as check


def samples(rows, ref, stock):
    result = {}
    for arm in check.ARMS:
        # Reassemble one 24-request pass per pair. AB and BA alternate.
        group = sorted(
            (r for r in rows if r["arm"] == arm), key=lambda r: (r["pair"], r["index"])
        )
        ev.check(
            [(r["pair"], r["index"]) for r in group]
            == [(j, i) for j in range(2) for i in range(24)],
            "Missing repeat or duplicate tag",
        )
        result[arm] = []
        for r in group:
            i = r["index"]
            t = ref["run"]["timed"][i]["events"]
            ev.check(ev.fingerprint(t) == r["schedule"], "Different block decisions")
            v = external.draft.sample(r, ref["proof"][i], stock["samples"][i])
            steps = external.draft.dash.events(t, r["tokens"], 512, "mtp")
            v.update(rounds=steps["blocks"], matched=steps["matched"])
            result[arm].append(v)
    return result


def compare(arms, peer):
    groups = {**arms, "hibana": peer}
    contrasts = external.pairs(groups)
    within = contrasts["base/unrolled"]
    ev.check(
        within["same_outputs_24"] == 24 and within["relative_tokens_per_round"] == 1,
        "Different mixed answers or verification counts",
    )
    metrics = {k: external.gap.groups(v) for k, v in groups.items()}
    a, b, h = (metrics[k]["total"] for k in (*check.ARMS, "hibana"))
    # Account for any truncated final draft using delivered tokens.
    budget = 1000 * b["tokens_per_round"] / h["decode"]
    ev.check(
        math.isclose(budget / b["ms_per_round"], b["decode"] / h["decode"]),
        "Incorrect break-even rate",
    )
    return {
        "metrics": metrics,
        "comparisons": contrasts,
        "saved_ms_per_round": a["ms_per_round"] - b["ms_per_round"],
        "break_even_ms_per_round": budget,
        "remaining_ms_per_round": b["ms_per_round"] - budget,
    }


def calculate(root, folder, profile):
    control = check.reference(root, profile, False)
    _, _, stock, ref = control
    doc = ev.read(folder / (profile + ".json"))
    audit = check.audit(doc, profile, control, False)
    rows = check.validate_rows(doc["requests"], stock, ref)
    peer = external.gap.peer(root / "community/hibana-fast-12.json", stock)
    result = compare(samples(rows, ref, stock), peer)
    for key in check.ARMS:
        rates = result["metrics"][key]["total"]
        expected = audit["combined"][key]
        for k in ("all", "decode"):
            ev.check(
                math.isclose(rates[k], expected[k + "_tok_s"], rel_tol=1e-12),
                "Unpaired clock totals",
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=check.OUT)
    p.add_argument("--inputs", type=Path, default=check.OUT.parent)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = {k: calculate(a.inputs, a.folder, k) for k in check.PROFILES}
    target = a.folder / "gap.json"
    raw = json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        target.write_text(raw, encoding="utf-8")
    ev.check(target.read_bytes() == raw.encode(), "Changed mixed comparison")
    for k, v in d.items():
        print(k, v["saved_ms_per_round"], v["remaining_ms_per_round"])
