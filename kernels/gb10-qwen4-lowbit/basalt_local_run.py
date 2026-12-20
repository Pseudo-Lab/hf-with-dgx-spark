"""Replay a pinned Qwen4 model on half the conversations and verify every logit digest."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch

import basalt_distribution as score
import basalt_local_check as check
import basalt_quality_run as reference
import evidence as ev
import record as r
import retrieval_check
import search_check
import study
import wiki_trace


def evaluate(a, model, api, ref, entry, slab, expected, parent):
    meta, lo, which, _ = entry

    def device(values):
        return torch.tensor(values, device="cuda", dtype=torch.long)

    inputs = device(ref["tokens"][lo : lo + meta["tokens"]]).unsqueeze(0)
    with api.front.observe() as calls:
        logits = model(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            use_cache=True,
            return_dict=True,
            logits_to_keep=0,
        ).logits
    ev.check(
        logits.shape == (*inputs.shape, ev.V)
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous(),
        "Expected complete BF16 logits",
    )
    row = {
        "index": meta["index"],
        "bf16": wiki_trace.digest(logits, slab),
        "lanes": dict(Counter(k for k in calls if k.startswith("lane"))),
    }
    ev.check(
        all(value == expected[k] for k, value in (meta | row).items()),
        "Mismatch with prior full replay",
    )
    path = a.scratch / f"{meta['index']}.raw"
    selected = logits[0].index_select(0, device(which - lo))
    del logits
    if parent is None:
        row["assistant"] = score.write(path, selected)
    else:
        ev.check(parent["index"] == meta["index"], "Wrong conversation")
        base = score.read(path, selected.shape, parent["assistant"])
        peer = device(ref["topk_ids"][ref["row_off"][which]])
        targets = device(ref["tokens"][which + 1])
        row["values"] = score.compare(base, selected, targets, peer)
    return row


@torch.inference_mode()
def run(a):
    r.setup()
    profile = a.profile
    target, source, anchor = check.prior.target(a.inputs, profile, True)
    ref, entries = check.prior.suite.load(a.public)
    check.prior.reference([e[0] for e in entries])
    expected = check.selected(a.inputs, profile, a.fold, True)
    entries = {entry[0]["index"]: entry for entry in entries}
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = check.filename(a.folder, profile, a.fold)
    pending = dst.with_suffix(".pending")
    ev.check(not pending.exists(), "Unfinished measurement")
    base = None
    if profile != check.BASE:
        base = ev.read(check.filename(a.folder, check.BASE, a.fold))
        check.audit(base, a.inputs, check.BASE, a.fold, True, None)
        if dst.exists():
            check.audit(ev.read(dst), a.inputs, profile, a.fold, True, base)
            print("Reused verified measurement", profile, a.fold)
            return
    torch.cuda.reset_peak_memory_stats()
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=profile,
        source=source,
        fold=a.fold,
        public=check.public(a.inputs, profile, True)["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        records=[],
    )
    ev.check(d["revision"] == target["revision"], "Wrong revision")
    if base is not None:
        d["baseline"] = base["verified"]
    with ExitStack() as stack:
        model, api = reference.load(a, d, stack, anchor)
        slab = torch.empty(32 << 20, dtype=torch.uint8)
        for j, prior in enumerate(expected):
            parent = base["records"][j] if base is not None else None
            row = evaluate(
                a, model, api, ref, entries[prior["index"]], slab, prior, parent
            )
            d["records"].append(row)
            if j == 0 or not (j + 1) % 25:
                print(
                    profile,
                    a.fold,
                    j + 1,
                    len(expected),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    if dst.exists():
        old = ev.read(dst)
        check.audit(old, a.inputs, profile, a.fold, True, base)
        ev.check(
            profile == check.BASE
            and d["records"] == old["records"]
            and d["build"] == old["build"],
            "Refusing inconsistent scratch replay",
        )
        return
    r.save(pending, d)
    rows = check.audit(ev.read(pending), a.inputs, profile, a.fold, True, base)
    if rows:
        print(check.aggregate(rows)["mean"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "public", "folder", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("fold", type=int, choices=check.FOLDS)
    run(p.parse_args())
