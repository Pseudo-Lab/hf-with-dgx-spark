"""Check full-generation documents against the held-out Basalt W3 control."""

import argparse
import json
from pathlib import Path

import evidence as ev
import narrow_experts_check as narrow
import retrieval_check
import search_check
import w3_gate_trace_check as trace
from evidence import check

OUT = trace.OUT.with_name("w3-gate-full")
SOURCE = trace.SOURCE | {
    "w3_gate_full_check.py",
    "w3_gate_full_run.py",
    "w3_gate_cli_run.py",
    "generate.py",
}
CASES = (*narrow.CASES, "struct")
PAIRS = (False, True, True, False)


def choose(result):
    # Pick exactly one policy from the independent operation replay. Retain
    # the baseline even if none of the fused kernels improve its time.
    candidates = result["all"]["ms"]
    check(
        candidates.keys() == trace.MODES.keys()
        and all(ev.finite(x) and x > 0 for x in candidates.values()),
        "Incomplete candidate sweep",
    )
    return min(
        (m for m in trace.MODES if m != "split"), key=lambda m: (candidates[m], m)
    )


def schedule(candidate):
    check(candidate in trace.MODES and candidate != "split", "Invalid gate")
    modes = ("split", candidate)
    rows = []
    for i, reverse in enumerate(PAIRS):
        keys = CASES if i % 2 == 0 else CASES[::-1]
        for j, mode in enumerate(modes[::-1] if reverse else modes):
            rows.extend((i, mode, key) for key in (keys if j == 0 else keys[::-1]))
    return rows


def selection(root, git):
    folder = root / trace.OUT.name
    result = trace.verify(folder, root, git)
    return {
        "parent": ev.read(folder / "measure.json")["verified"],
        "gate": choose(result),
        "target": narrow.base.policy(),
        "replay": narrow.REPLAY,
        "keys": list(CASES),
    }


def summarize(runs, candidate, proof, events):
    rows = {}
    for row, expected in zip(runs, schedule(candidate), strict=True):
        i, mode, key = expected
        check(
            type(row["pair"]) is int
            and (row["pair"], row["mode"], row["case"]) == expected,
            "Changed trial order",
        )
        narrow.equal(row, key, proof[key], events[key])
        rows[i, mode, key] = row
    result = {}
    for name, keys in [(k, (k,)) for k in CASES] + [
        ("free", narrow.CASES),
        ("all", CASES),
    ]:
        count = sum(proof[k]["tokens"] for k in keys)
        times = {}
        for mode in ("split", candidate):
            samples = [[rows[i, mode, k] for k in keys] for i in range(len(PAIRS))]
            total = [sum(r["total_ns"] for r in sample) for sample in samples]
            first = [sum(r["first_ns"] for r in sample) for sample in samples]
            times[mode] = {
                "ms": [t / 1e6 for t in total],
                "first_ms": [t / 1e6 for t in first],
                "tps": count * len(PAIRS) * 1e9 / sum(total),
                "decode_tps": (count - len(keys))
                * len(PAIRS)
                * 1e9
                / (sum(total) - sum(first)),
            }
        x, y = times.values()
        ratios = [a / b for a, b in zip(x["ms"], y["ms"], strict=True)]
        result[name] = {
            "tokens": count,
            "runs": times,
            "speed": y["tps"] / x["tps"],
            "decode_speed": y["decode_tps"] / x["decode_tps"],
            "paired": ratios,
            "wins": sum(r > 1 for r in ratios),
        }
    return result


def audit(d, root, git):
    _, mtp = narrow.prior.control(root, git)
    reference, source, _ = narrow.base.quality.target(root, narrow.base.PROFILE, git)
    retrieval_check.provenance(d, reference, SOURCE, git, builds=search_check.BUILDS)
    config = selection(root, git)
    check(
        d["source"] == source
        and d["config"] == config
        and d["anchor"] == mtp["verified"]
        and d["fixtures"] == mtp["fixtures"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 100 * 2**30
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Wrong model or policy",
    )
    gate = config["gate"]
    proof = {k: mtp["proof"][k] for k in CASES}
    events = {k: mtp["verified_cases"][narrow.REPLAY][k] for k in CASES}
    expected = {
        m: {
            "proof": proof,
            "events": events,
            "capture": {str(n): trace.expected(m) for n in narrow.WIDTHS},
        }
        for m in ("split", gate)
    }
    check(
        ev.fingerprint(d["checks"]) == ev.fingerprint(expected),
        "Changed gate, generation or cache",
    )
    blocks = {
        k: sum(v[0] for w, v in events[k]["widths"].items() if int(w) in narrow.WIDTHS)
        for k in CASES
    }
    check(min(blocks.values()) > 0, "Missing short verification")
    return {
        "gate": gate,
        "narrow_blocks": blocks,
        "logits": ev.V * sum(x["tokens"] for x in proof.values()),
        "times": summarize(d["runs"], gate, proof, events),
    }


OPTIONS = [
    "--engine",
    "stream",
    "--jsonl",
    "--prompt-ids",
    "--w3-narrow",
    "--reserve-gib",
    "20",
    "--window-limit",
    "16",
    "--prompt-mixer",
    "--retain-prefill",
    "--fused-gate-prefill",
    "--rust-int8-mtp7",
    "--rust-shortlist",
    "--periodic-fields",
    "--linked-layout",
    "quad",
    "--linked-state",
    "--linked-qsa",
    "--linked-vocab128",
    "--linked-shared",
    "--linked-experts",
    "reuse",
    "--rust-gate-kv",
    "--rust-scan",
    "--fused-delta-prepare",
    "--fused-residual",
    "--pipelined-qsa",
    "--sparse-values",
    "--expert-tile",
    "32",
    "--attn-tile",
    "32",
    "--rust-mixer",
    "--max-new-tokens",
    "1200",
    "--capacity",
    "32768",
]
FIELDS = ["w3_gate", "w3_narrow", "rust_w3", "prompt_tokens", "eos", "periodic_blocks", "linked_layout", "linked_experts", "linked_shared", "linked_state", "linked_qsa", "linked_vocab128", "linked_vocab32", "expert_tile", "attn_tile", "window_limit", "rust_mixer"]


def cli(d, receipt):
    gate = d["config"]["gate"]
    results = {}
    for key in narrow.CASES:
        proof = d["checks"][gate]["proof"][key]
        results[key] = {
            "w3_gate": gate,
            "w3_narrow": list(narrow.WIDTHS),
            "rust_w3": True,
            "prompt_tokens": narrow.base.bench.LENGTHS[key],
            "eos": proof["eos"],
            "periodic_blocks": d["checks"][gate]["events"][key]["periodic"],
            "linked_layout": "quad",
            "linked_experts": "reuse",
            "linked_shared": True,
            "linked_state": True,
            "linked_qsa": True,
            "linked_vocab128": True,
            "linked_vocab32": True,
            "expert_tile": 32,
            "attn_tile": 32,
            "window_limit": 16,
            "rust_mixer": True,
            "output": proof["output"],
            "tokens": proof["tokens"],
        }
    expected = {
        "parent": d["verified"],
        "options": OPTIONS,
        "gate": gate,
        "captured": {str(n): trace.LAYERS for n in narrow.WIDTHS},
        "results": results,
    }
    check(
        ev.fingerprint(receipt) == ev.fingerprint(expected),
        "Changed CLI selection, capture or IDs",
    )


def verify(folder, root, git, *, write=False):
    d = ev.read(folder / "measure.json")
    out = audit(d, root, git)
    cli(d, ev.read(folder / "cli.json"))
    f = folder / "summary.json"
    if write:
        with f.open("x") as w:
            json.dump(out, w, indent=2, allow_nan=False)
            w.write("\n")
    check(out == ev.read(f), "Changed generation summary")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = verify(a.folder, a.inputs, a.git, write=a.write)
    print(result["gate"], result["times"]["all"])
