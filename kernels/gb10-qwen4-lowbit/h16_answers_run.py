"""Compare all W3 and H16 scores and separately time the same 450 greedy responses."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import h16_answers_check as check
import h16_run as mma
import holdout
import record as r
import retrieval_check
import rust_evaluation
import signed_check
import study


@torch.inference_mode()
def run(a):
    mixed = a.profile == check.mma.FIT3
    ring = mixed or a.profile == check.mma.inv.BASE
    ev.check(
        mixed == a.rust_cyclic and not (mixed and a.rust_w3),
        "Only use --rust-cyclic with ring-fit3",
    )
    ev.check(
        not a.shared or a.profile == "parity-h16",
        "Use the parity-h16 control for shared dictionaries",
    )
    ev.check(
        not a.signed or a.rust_w3 and a.profile == check.mma.inv.BASE,
        "Use --signed with --rust-w3 and ring-mid",
    )
    vector = mixed or a.rust_w3
    ev.check(ring or not a.rust_w3, "Rust W3 requires the cyclic W3 cache")
    output = a.out / (a.profile + ".json")
    ev.check(not output.exists(), "Use a new output path")
    r.setup()
    base = ev.read(a.holdout / "reference.json")
    control, labels = check.paired_control(a.folder, a.profile, a.records, base, True)
    sources = [
        retrieval_check.source(k)
        for k in sorted(check.SOURCES | (signed_check.SOURCES if a.signed else set()))
    ]
    path = a.private / (a.profile + ".safetensors")
    sha = study.file_hash(path)
    ev.check(sha == control["cache"]["sha256"], "Changed compressed weights")
    data = r.environment(sources)
    bits = check.expert_check.PACK
    builds = check.mma.BUILDS
    data.update(
        build={p.name: study.experiment.check_build(p) for p in builds},
        control=control["verified"],
        baseline=labels["verified"],
        profile=a.profile,
        method="S"
        if a.shared
        else "M"
        if mixed
        else "W"
        if a.rust_w3
        else "T"
        if ring
        else "D",
        inputs=holdout.INPUT_SHA,
        depth=7,
        projection_bits=bits,
        cache=sha,
        screen_head=False,
    )
    cases = list(holdout.questions(r.q))
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    api, rust, att, rms = [kernels.get_local_kernel(p / "build") for p in builds]
    model, data["load_s"] = mma.clock(lambda: api.load_cache(a.root, path))
    study.equal(
        mma.inspect(model, ring=ring, control=control),
        check.mma.layout(control, False),
        "Input model",
    )
    data["source_matrices"] = mma.decoded(api, model, independent=True)
    _, data["prepare_s"] = mma.clock(
        lambda: api.prepare_(
            model,
            rust_h16=not ring,
            rust_w3=a.rust_w3,
            rust_cyclic=mixed,
            h16_shared=a.shared,
        )
    )
    data["storage"] = mma.inspect(model, ring=ring, control=control)
    study.equal(data["storage"], check.mma.layout(control, True), "Expert permutation")
    accelerated.release()
    draft, data["draft_s"] = mma.clock(
        lambda: api.load_mtp(
            a.root, depth=7, adaptive=True, binary=rust, projection_bits=tuple(bits)
        )
    )
    data["packed_layers"] = sum(
        isinstance(m, rust.DraftVector) for m in draft.network.modules()
    )
    data["draft_bytes"] = draft.nbytes
    print("prepared", data["profile"], data["draft_bytes"], flush=True)
    start = r.clock()
    with ExitStack() as stack:
        with api.front.observe(graph_only=vector or a.shared) as captures:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=True,
                    draft=draft,
                    screen_head=False,
                    retain_prefill=True,
                    rust_int8=a.signed,
                    capacity=2048,
                )
            )
        data["capture_s"] = (r.clock() - start) / 1e9
        observed = (
            "ph_up",
            "ph_down",
            "pr_up",
            "pr_down",
            "pw_up",
            "pw_down",
            "ps_up",
            "ps_down",
            "w2_up",
            "w2_down",
            "w3_up",
            "w3_down",
        )
        if vector:
            observed += ("tc_up", "tc_down", "tc2_up", "tc2_down")
            data["rust_matrices"] = sum(
                getattr(w, f"rust_w{w.bits}", False) for w in mma.matrices(model)
            )
        if a.shared:
            data["shared_matrices"] = sum(w.h16_shared for w in mma.matrices(model))
            observed += ("tc_up", "tc_down")
        data["calls"] = [k for k in captures if k in observed]
        data["prefill_bytes"] = runner.prefill_bytes
        check.projections(data, rust_w3=a.rust_w3, control=control, shared=a.shared)
        ev.check(
            runner.head is None
            and data["packed_layers"] == 4
            and data["prefill_bytes"] == check.greedy_check.RESIDENT
            and data["draft_bytes"] == check.expert_check.draft_bytes(bits),
            "Incomplete setup",
        )
        if a.signed:
            import signed_probe

            data["signed"] = signed_probe.compare(api, runner, tok, control, captures)
            r.save(output.with_suffix(".partial"), data)
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, control["traces"], "Compressed traces and caches")
        data["traces"] = ev.fingerprint(traces)
        data["full"] = rust_evaluation.collect(runner, tok, cases, labels["results"], 7)
        torch.cuda.reset_peak_memory_stats()
        data["timed"] = rust_evaluation.time_ids(
            runner, tok, cases, labels["results"], 7
        )
        data["peak"] = torch.cuda.max_memory_allocated()
    del runner, draft
    accelerated.release()
    if a.shared:
        hproj = importlib.import_module(api.__name__ + ".hproj")
        data["decoded"] = [
            accuracy.checksum(hproj.audit_weights(w)) for w in mma.matrices(model)
        ]
    elif vector:
        w3 = importlib.import_module(api.__name__ + ".w3")
        data["decoded"] = [
            accuracy.checksum(w3.audit_weights(w)) for w in mma.matrices(model)
        ]
    else:
        data["decoded"] = mma.decoded(api, model, independent=False)
    study.equal(data["decoded"], data["source_matrices"], "Post-run weights")
    data["verified"] = ev.fingerprint(data)
    summary = check.audit(
        data,
        control,
        labels,
        git=True,
        rust_w3=a.rust_w3,
        shared=a.shared,
        signed=a.signed,
    )
    r.save(output, data)
    if a.signed:
        output.with_suffix(".partial").unlink()
    print(summary["logits"], summary["rates"]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    for name in ("folder", "records", "holdout", "private", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rust-w3", action="store_true")
    p.add_argument("--rust-cyclic", action="store_true")
    p.add_argument("--shared", action="store_true")
    p.add_argument("--signed", action="store_true")
    run(p.parse_args())
