"""Cross-check two independent runs of Rust draft search against the same 450 responses."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import expert_check
import final_summary
import greedy_check
import holdout
import response_check
import retrieval_check
import search_check

DEST = ev.OUT.parent / "rust-evaluation"
SOURCES = (
    response_check.SOURCES
    | final_summary.EXPERIMENT
    | search_check.SOURCES
    | {"rust_evaluation.py", "rust_check.py", "search_check.py"}
) - {"search_run.py"}
PACKED = SOURCES | expert_check.SOURCES


def controls(records, panel, *, git):
    ref = ev.read(records / "reference.json")
    target = ev.read(records / "lossless-plus.json")
    original = ev.read(panel / "reference.json")
    prior = ev.read(panel / "lossless-plus.json")
    ev.validate(ref, ref)
    ev.validate(target, ref)
    final_summary.audit(original, original, ref, git)
    final_summary.audit(prior, original, target, git)
    ev.check(original["results"] == prior["results"], "Baseline holdout drift")
    return ref, target, original, prior


def rates(rows, labels):
    result = {}
    for task in ("all", "kmmlu", "ko", "en"):
        pairs = [
            (r, b)
            for r, b in zip(rows, labels, strict=True)
            if task == "all" or b["task"] == task
        ]
        times, subset = zip(*pairs, strict=True)
        keys = response_check.metric(subset, [r["total_ns"] / 1e6 for r in times])
        amount = sum(r["output_tokens"] - 1 for r in times)
        duration = sum(r["last_ns"] - r["first_ns"] for r in times)
        keys.update(
            first_ms=median(r["first_ns"] for r in times) / 1e6,
            decode_s=duration / 1e9,
            decode_tok_s=amount * 1e9 / duration if duration else None,
        )
        result[task] = keys
    return result


def detail(data, labels, *, wide=False, screened=True):
    scores = data["full"]
    timed = data["timed"]
    ev.check(len(labels) == len(scores) == len(timed) == 450, "Incomplete Rust panel")
    for row, baseline in zip(scores, labels, strict=True):
        ev.check(
            row["row_digest"] == ev.fingerprint(baseline)
            and row["logits_sha256"] == baseline["logits_sha256"]
            and row["output_tokens"] == baseline["length"]
            and row["ids_sha256"] == baseline["ids_sha256"]
            and row["output_sha256"] == baseline["output_sha256"]
            and row["eos"] is baseline["eos"],
            "Different original logits, labels or tokens",
        )
    response_check.match(timed, labels)
    depth = 7 if wide else 5
    full = greedy_check.coverage(scores, depth, False, mtp_wide=wide)
    timing = greedy_check.coverage(timed, depth, screened, mtp_wide=wide)
    ev.check(full == timing, "Different proposal workload")
    for x, y in zip(scores, timed, strict=True):
        ev.check(
            all(
                x[k] == y[k] for k in ("matched", "checked", "drafted", "single_steps")
            ),
            "Different proposal distribution",
        )
    total = sum(r["length"] for r in labels)
    return {
        "positions": total,
        "logits": total * ev.V,
        "requests": len(timed),
        "proposals": timing,
        "rates": rates(timed, labels),
    }


def placement(
    data, target, experts, *, wide=False, head_qkv=False, gate_kv=False, attn_proj=False
):
    ev.check(
        ("gate_kv" in data) == gate_kv and (not gate_kv or head_qkv),
        "Wrong gate/KV projection configuration",
    )
    extra_keys = {"extra", "extra_native", "extra_s"}
    ev.check(
        (extra_keys.intersection(data) == (extra_keys if attn_proj else set()))
        and (
            not attn_proj
            or (gate_kv and ev.finite(data["extra_s"]) and data["extra_s"] > 0)
        ),
        "Wrong additional attention projections",
    )
    if gate_kv:
        expert_check.check_gates("C", data["gate_kv"])
    ev.check(
        data.get("depth", 5) == (7 if wide else 5) and (experts or not wide),
        "Wrong MTP policy",
    )
    ev.check(
        ("qkv" in data) == head_qkv
        and ("qkv_native" in data) == head_qkv
        and ("screen_bits" in data) == head_qkv
        and (not head_qkv or (wide and data["screen_bits"] == 4)),
        "Mismatched QKV and screening options",
    )
    if experts:
        storage = expert_check.footprint(True, target["model_bytes"])
        if head_qkv:
            expert_check.check_qkv(data["qkv_native"], False)
            expert_check.check_qkv(data["qkv"], True)
            storage["total"] += data["qkv"]["bytes"] - data["qkv_native"]["bytes"]
        if attn_proj:
            before = expert_check.extra_size(data["extra_native"], False)
            after = expert_check.extra_size(data["extra"], True)
            storage["total"] += after - before
        ev.check(
            data["storage"] == storage
            and data["draft"] == "mtp-w8a8-w4a8"
            and data["projection_bits"] == expert_check.METHODS["C"][1]
            and data["packed_layers"] == 4
            and data["draft_bytes"] == expert_check.draft_bytes(data["projection_bits"])
            and ev.finite(data["switch_s"])
            and data["switch_s"] > 0,
            "Mismatched packed experts or MTP",
        )
    else:
        ev.check(
            data["draft"] == "rust-mtauto"
            and data["draft_bytes"] == 1717249536 + 71516160
            and not {
                "storage",
                "projection_bits",
                "packed_layers",
                "switch_s",
            }.intersection(data),
            "Expected original MTP proposal weights",
        )


def validate(
    data,
    ref,
    target,
    original,
    prior,
    *,
    git,
    experts=False,
    wide=False,
    head_qkv=False,
    gate_kv=False,
    attn_proj=False,
):
    retrieval_check.provenance(
        data, ref, PACKED if experts else SOURCES, git, builds=search_check.BUILDS
    )
    placement(
        data,
        target,
        experts,
        wide=wide,
        head_qkv=head_qkv,
        gate_kv=gate_kv,
        attn_proj=attn_proj,
    )
    ev.check(
        data["control"] == original["verified"]
        and data["prior"] == prior["verified"]
        and data["inputs"] == holdout.INPUT_SHA
        and data["profile"] == "lossless-plus"
        and data["weights"] == ev.fingerprint(target["weights"])
        and data["model_bytes"] == target["model_bytes"]
        and data["index_bytes"]
        == (expert_check.GROUPED_INDEX if head_qkv else greedy_check.INDEX_BYTES)
        and data["prefill_bytes"] == greedy_check.RESIDENT
        and data["traces"] == ev.fingerprint(ref["traces"]),
        "Unpaired model or run",
    )
    return detail(data, original["results"], wide=wide)


def compare(
    data,
    controls,
    response,
    *,
    git,
    experts=False,
    wide=False,
    head_qkv=False,
    gate_kv=False,
    attn_proj=False,
):
    ref, target, original, prior = controls
    result = validate(
        data,
        *controls,
        git=git,
        experts=experts,
        wide=wide,
        head_qkv=head_qkv,
        gate_kv=gate_kv,
        attn_proj=attn_proj,
    )
    key = "rates"
    summary = {}
    for source, record, model in [
        ("reference", original, ref),
        ("lossless-plus", prior, target),
    ]:
        other = ev.read(response / (source + ".json"))
        response_check.audit(other, record, model, git)
        measured = rates(other["requests"], record["results"])
        for task, values in measured.items():
            own = result[key][task]
            values["relative_wall"] = values["wall_seconds"] / own["wall_seconds"]
            values["relative_decode"] = (
                values["decode_s"] / own["decode_s"] if own["decode_s"] else None
            )
        summary[source] = measured
    result["controls"] = summary
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--holdout", type=Path, default=final_summary.DEST)
    p.add_argument("--response", type=Path, default=ev.OUT.parent / "response")
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--experts",
        action="store_true",
        help="Check packed MTP with lossless Rust experts",
    )
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--wide",
        action="store_true",
        help="Check the seven-proposal W8A8/W4A8 evaluation",
    )
    p.add_argument(
        "--head-qkv",
        action="store_true",
        help="Check wide MTP with grouped W4 screening and CUDA Rust QKV",
    )
    p.add_argument(
        "--gate-kv",
        action="store_true",
        help="Require Rust shared gates and K/V in addition to QKV",
    )
    p.add_argument(
        "--attn-proj",
        action="store_true",
        help="Use gate/KV and the 80 additional lossless attention projections with joint QKV and Z",
    )
    a = p.parse_args()
    if a.attn_proj:
        a.gate_kv = True
        if a.folder == DEST:
            a.folder = ev.OUT.parent / "attn-proj-evaluation"
    if a.gate_kv:
        a.head_qkv = True
        if a.folder == DEST:
            a.folder = ev.OUT.parent / "gate-kv-evaluation"
    if a.head_qkv:
        a.wide = True
        if a.folder == DEST:
            a.folder = ev.OUT.parent / "head-qkv-evaluation"
    if a.wide:
        a.experts = True
        if a.folder == DEST:
            a.folder = ev.OUT.parent / "wide-evaluation"
    if a.experts and a.folder == DEST:
        a.folder = ev.OUT.parent / "expert-evaluation"
    summary = compare(
        ev.read(a.folder / "rust.json"),
        controls(a.records, a.holdout, git=a.git),
        a.response,
        git=a.git,
        experts=a.experts,
        wide=a.wide,
        head_qkv=a.head_qkv,
        gate_kv=a.gate_kv,
        attn_proj=a.attn_proj,
    )
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    f = a.folder / "summary.json"
    if a.write:
        f.write_text(text)
    ev.check(f.read_text() == text, "Stale Rust panel")
    print(text, end="")
