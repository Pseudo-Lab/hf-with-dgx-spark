"""Recompute shared-prefill, complete-answer and FIFO proofs without a GPU."""

import argparse
import json
from pathlib import Path
from statistics import median

import drain_check as drain
import evidence as ev
import holdout
import many_check as many
import micro_check as micro
import refill_check as fifo
import retrieval_check
import search_check

OUT = ev.OUT.parent / "packed-queue"
PROFILES = (micro.PEER, micro.PROFILE)
MIXED = ("spread4", "blend4", "channel4")
PANELS = {"attn_tile": 32, "expert_tile": 32, "rust_mixer": True}
WIDTH = drain.WIDTH
GROUP = 8
ORDER = (1, GROUP, GROUP, 1)
WAVE = tuple(range(24)) + tuple(range(250, 274))
SOURCES = (
    micro.SOURCES | drain.SOURCES | {"packed_queue_check.py", "packed_queue_run.py"}
)


def args(p):
    p.add_argument("--panel", type=Path, default=ev.OUT.parent / "holdout")
    p.add_argument("--parity", type=Path, default=ev.OUT.parent / "parity-model")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--micro", type=Path, default=micro.OUT)


def sources(profile, *, shared=False):
    if profile in MIXED:
        import blend_check

        return SOURCES | blend_check.SOURCES | {"int8_panel_check.py"}
    return SOURCES | {"int8_panel_check.py"} if shared else SOURCES


def references(a, profile):
    if profile in MIXED:
        import blend_check as bc

        panel = a.panel.parent
        ev.check(
            a.records.parent == a.parity.parent == a.micro.parent == panel,
            "Use one set of mixed-layout references",
        )
        folder = panel / ("channel4" if profile == "channel4" else "blend4")
        refs = bc.references(panel, a.git)
        w = ev.read(folder / "weights.json")
        ev.check(profile in bc.weights(w, refs, git=a.git), "Expected mixed profile")
        t, c, d = [
            ev.read(folder / profile / (mode + ".json"))
            for mode in ("target", "classic", "answers")
        ]
        bc.target(t, refs, w, profile, git=a.git)
        bc.classic(c, refs, w, t, profile, git=a.git)
        bc.answers(d, refs, w, t, c, profile, git=a.git)
        return refs["ref"], c, d, t["cache"]
    ev.check(profile in PROFILES, "Unexpected packed profile")
    ref, base, prior = micro.controls(a.records, a.panel, a.parity, a.git)
    if profile == micro.PEER:
        ctrl, labels = micro.prior_check.paired_control(
            a.parity, profile, a.records, base, a.git
        )
        return ref, ctrl, labels, ctrl["cache"]["sha256"]
    payload, ctrl, labels = [
        ev.read(a.micro / (key + ".json")) for key in ("weights", "classic", "answers")
    ]
    micro.weights(payload, ref, prior, a.git)
    micro.classic(ctrl, payload, ref, a.git)
    micro.answers(labels, payload, ctrl, base, ref, a.git)
    return ref, ctrl, labels, payload["cache"]


def rows(steps, moves):
    size = WIDTH
    last = total = 0
    for t, old, new, _ in moves:
        ev.check(
            type(t) is int
            and last <= t < steps
            and old == size
            and new < old
            and new in drain.TIERS,
            "Bad replay width",
        )
        total += (t - last) * size
        size = new
        last = t
    return total + (steps - last) * size


def segment(row, labels, tag, reverse, *, ahead=0):
    ev.check(
        "screened" not in row
        and type(row["full_head_rows"]) is int
        and row["full_head_rows"] == rows(row["steps"], row["transitions"]),
        "Wrong full head count",
    )
    # The historical checker calls all graph rows 'screened'. The packed
    # target materializes every vocabulary score on every graph row.
    adapted = dict(row, screened=row["full_head_rows"])
    drain.audit_segment(adapted, labels, tag, reverse, True, ahead=ahead)
    return adapted


def heads(lengths):
    sizes = []
    total = used = 0
    for n in lengths:
        ev.check(type(n) is int and 1 <= n <= 2048, "Invalid admission")
        if n < 13 or total + n > 2048 or used == GROUP:
            sizes.append(used)
            total = used = 0
        if n >= 13:
            total += n
            used += 1
    return sum(n >= 2 for n in sizes + [used])


def prefill(waves, labels):
    times = {1: [], GROUP: []}
    cells = 0
    for wave, ix in zip(waves, (WAVE, WAVE[::-1]), strict=True):
        proof = wave["proof"]
        ev.check(wave["joint"] == ev.fingerprint(proof), "Changed prefill")
        ev.sha(wave["first"])
        groups = heads([r["length"] for r in proof])
        ev.check(
            groups > 0 and wave["plans"] == 40 * groups and wave["heads"] == groups,
            "Missing shared calls",
        )
        for row, i in zip(proof, ix, strict=True):
            ev.check(row["ids"] == labels[i]["ids_sha256"], "Wrong input order")
            ev.sha(row["logits"])
            cells += ev.cache_size(row["cache"], row["length"])
        for row, n in zip(wave["runs"], ORDER, strict=True):
            ev.check(
                row["width"] == n
                and row["first"] == wave["first"]
                and type(row["ns"]) is int
                and row["ns"] > 0,
                "Changed prefill timing or picks",
            )
            times[n].append(row["ns"])
    ev.check(
        waves[0]["proof"] == waves[1]["proof"][::-1],
        "Request order changed cache or logits",
    )
    a, b = (median(times[n]) / 1e9 for n in times)
    return {
        "requests": len(WAVE),
        "comparisons": 2 * len(WAVE),
        "elements": cells,
        "logits": 2 * len(WAVE) * ev.V,
        "serial_seconds": a,
        "shared_seconds": b,
        "speedup": a / b,
    }


def mixed_calls(width, trace):
    """Require the exact 40-layer attention, mixer and mixed expert launch sequence."""
    import int8_panel_check as panels

    ev.check(
        len(trace) == 640 and trace == trace[:80] * 8, "Missing single-request launches"
    )
    expected = panels.graph_calls(width, "shared", micro.PROFILE, mixer=True)
    projection = iter(trace[:80])
    for j, op in enumerate(expected):
        if op in ("p4_tiles_up", "p4_tiles_down"):
            side = op.rsplit("_", 1)[1]
            ref = next(projection)
            ev.check(
                ref in ("p4_" + side, "w3_" + side), "Unexpected packed projection"
            )
            expected[j] = ref.replace("_", "_tiles_")
    ev.check(next(projection, None) is None, "Unaccounted mixed projection")
    return expected


def expected_calls(profile, answers):
    if profile in MIXED:
        return mixed_calls(WIDTH, answers["calls"])
    import int8_panel_check as panels

    return panels.graph_calls(WIDTH, "shared", profile, mixer=True)


def audit_panels(d, profile, answers, *, shared):
    mixed = profile in MIXED
    ev.check(
        type(shared) is bool and not (mixed and shared), "Ambiguous tile selection"
    )
    if mixed or shared:
        ev.check(
            ev.fingerprint(d["panels"]) == ev.fingerprint(PANELS)
            and d["calls"] == expected_calls(profile, answers),
            "Unexpected packed launch sequence or precision",
        )
    else:
        ev.check(not ({"panels", "calls"} & d.keys()), "Unexpected shared launch")
    if mixed:
        ev.check(d["restored"] == answers["restored"], "Wrong restored matrix")


def header(d, refs, profile, git, *, shared=False, extra=frozenset()):
    ref, ctrl, answers, sha = refs
    retrieval_check.provenance(
        d, ref, sources(profile, shared=shared) | extra, git, builds=search_check.BUILDS
    )
    audit_panels(d, profile, answers, shared=shared)
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["profile"] == profile == answers["profile"]
        and d["cache"] == sha
        and d["control"] == ctrl["verified"]
        and d["answers"] == answers["verified"]
        and d["inputs"] == holdout.INPUT_SHA
        and d["capacity"] == 2048
        and d["traces"] == ev.fingerprint(ctrl["traces"])
        and d["width"] == WIDTH
        and d["group"] == GROUP
        and d["tiers"] == list(drain.TIERS[:-1])
        and d["prefill_bytes"] == micro.greedy_check.RESIDENT
        and d["delta_bytes"] == 7864320
        and type(d["gate_kv_bytes"]) is int
        and d["gate_kv_bytes"] >= 0
        and (d["gate_kv_bytes"] > 0) == (profile == micro.PEER)
        and type(d["peak"]) is int
        and d["peak"] >= d["prefill_bytes"]
        and type(d["setup_ns"]) is int
        and d["setup_ns"] > 0,
        "Changed layout or target",
    )
    labels = answers["results"]
    ev.check(
        len(labels) == 450
        and d["full"] == ev.fingerprint(many.natural_case(range(450), labels)),
        "Changed 450 full responses",
    )
    return labels


def audit(d, refs, profile, git, *, shared=False):
    labels = header(d, refs, profile, git, shared=shared)
    out = {
        "prefill": prefill(d["waves"], labels),
        "raw_logits": ev.V * sum(y["length"] for y in labels),
        "runs": [],
    }
    for run, rev in zip(d["runs"], (False, True), strict=True):
        ev.check(run.keys() == fifo.SPLITS.keys(), "Missing queue")
        parts = []
        for tag, row in run.items():
            parts.append(segment(row, labels, tag, rev))
            if not rev:
                ev.check(
                    row["transitions"] == d["checked_moves"][tag], "Unchecked slot move"
                )
        result = fifo.stats(parts, labels, WIDTH)
        result["correct_per_minute"] = result["correct"] * 60 / result["wall_seconds"]
        out["runs"].append(result)
    out["mean_wall_seconds"] = sum(x["wall_seconds"] for x in out["runs"]) / 2
    out["tokens_per_second"] = out["runs"][0]["tokens"] / out["mean_wall_seconds"]
    out["correct_per_minute"] = (
        out["runs"][0]["correct"] * 60 / out["mean_wall_seconds"]
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", nargs="?", type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--mixed", action="store_true")
    modes.add_argument("--shared", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    target = "blend-queue" if a.mixed else "shared-queue" if a.shared else OUT.name
    a.folder = a.folder or OUT.parent / target
    out = {
        k: audit(
            ev.read(a.folder / (k + ".json")),
            references(a, k),
            k,
            a.git,
            shared=a.shared,
        )
        for k in (MIXED if a.mixed else PROFILES)
    }
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_text(
            json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    ev.check(ev.read(dst) == out, "Stale summary")
    print("Matched full raw logits, grouped prompt states and both FIFO schedules")
