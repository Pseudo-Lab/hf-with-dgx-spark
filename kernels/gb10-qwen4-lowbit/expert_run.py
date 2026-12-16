"""Matched two-factor GB10 study. All four cells must reproduce the BF16 target."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import block_run
import evidence as ev
import expert_check as check
import greedy_check
import record as r
import retrieval_check
import search_check
import study
import verify_weights


def sizes(model):
    layers = model.model.language_model.layers
    parts = [
        v for layer in layers for v in (layer.mlp.experts.up, layer.mlp.experts.down)
    ]
    formats = sorted({w.bits for w in parts})
    if len(formats) != 1 or len(parts) != 80:
        raise ValueError("Expected a uniform lossless expert layout")
    return {
        "bits": formats[0],
        "matrices": len(parts),
        "experts": sum(w.nbytes for w in parts),
        "side": sum(w.literals.nbytes for w in parts),
        "total": sum(t.nbytes for t in model.state_dict().values()),
    }


@torch.inference_mode(False)
@torch.no_grad()
def switch(api, model, to_rust):
    if to_rust:
        api.model.interleave_experts_(model, rust_experts=True)
        return
    for block in model.model.language_model.layers:
        experts = block.mlp.experts
        for key in ("up", "down"):
            old = getattr(experts, key)
            if old.bits != 11:
                raise ValueError("Expected CUDA Rust expert storage")
            raw = old.restore()
            packed = api.lossless.encode(raw)
            api.kernels.loss_frag.transform(packed)
            if not torch.equal(
                raw.view(torch.int16), api.kernels.unpack(packed).view(torch.int16)
            ):
                raise RuntimeError("Back conversion changed a BF16 value")
            setattr(experts, key, packed)
            del old, raw
        experts._storage = experts._signature()


def paired_counts(model, enabled):
    weights = [
        w
        for layer in model.model.language_model.layers
        for w in (layer.mlp.experts.up, layer.mlp.experts.down)
    ]
    ev.check(
        len(weights) == 80
        and all(w.bits == 11 and w.paired is enabled for w in weights),
        "Wrong expert format",
    )
    return [w.overflow_pairs for w in weights] if enabled else []


@torch.inference_mode(False)
@torch.no_grad()
def repack_experts(api, model, enabled, *, vectorized=False):
    # No direct casts between packed formats. Verify the old and new
    # representations independently, one projection at a time.
    mod = importlib.import_module(api.__name__ + ".exponent")
    layers = model.model.language_model.layers
    binding = mod.qualify(
        layers[0].mlp.experts.up.low.device, paired=enabled, vectorized=vectorized
    )
    for layer in layers:
        op = layer.mlp.experts
        ev.check(op._signature() == op._storage, "Changed expert weights")
        for key in ("up", "down"):
            old = getattr(op, key)
            ev.check(
                type(old) is mod.Exponents
                and (old.paired, old.vectorized) != (enabled, vectorized),
                "Wrong starting expert format",
            )
            setattr(
                op,
                key,
                mod.Exponents(
                    old.restore(), binding, paired=enabled, vectorized=vectorized
                ),
            )
            del old
        op._storage = op._signature()


def qkv_modules(model):
    return [
        block.linear_attn.in_proj_qkv
        for block in model.model.language_model.layers
        if block.layer_type == "linear_attention"
    ]


def qkv_size(model):
    matrices = [op.packed for op in qkv_modules(model)]
    ev.check(
        len(matrices) == 30 and len({w.bits for w in matrices}) == 1,
        "Expected one layout for 30 QKV matrices",
    )
    return {
        "bits": matrices[0].bits,
        "matrices": len(matrices),
        "bytes": sum(w.nbytes for w in matrices),
        "side": sum(getattr(w, "tiles", w).literals.nbytes for w in matrices),
    }


@torch.inference_mode(False)
@torch.no_grad()
def switch_qkv(api, model, to_rust, *, vectorized=False):
    if to_rust:
        mod = importlib.import_module(api.__name__ + ".qkv")
        mod.convert(*mod.select(model, vectorized=vectorized), vectorized=vectorized)
        return
    for op in qkv_modules(model):
        ev.check(op.packed.bits == 11, "Expected QKV tiles")
        raw = op.packed.restore()
        packed = api.lossless.encode(raw)
        api.lanes.transform(packed)
        if not torch.equal(
            raw.view(torch.int16), api.kernels.unpack(packed).view(torch.int16)
        ):
            raise RuntimeError("QKV rollback changed a BF16 value")
        op.packed = packed
        op._storage = op._signature()


def attention_modules(api, model):
    return [
        (attr, getattr(owner, attr))
        for owner, attr in api.dense.targets(model, "extended")
        if attr in check.EXTRA_SHAPES
    ]


def attention_size(api, model):
    groups = {kind: [] for kind in check.EXTRA_SHAPES}
    for attr, op in attention_modules(api, model):
        _, m, k = check.EXTRA_SHAPES[attr]
        ev.check(
            op.out_features == m and op.in_features == k, "Projection shape changed"
        )
        groups[attr].append(op.packed)
    result = {}
    for kind, parts in groups.items():
        ev.check(len({w.bits for w in parts}) == 1, "Expected uniform attention layout")
        result[kind] = {
            "bits": parts[0].bits,
            "matrices": len(parts),
            "bytes": sum(w.nbytes for w in parts),
            "side": sum(getattr(w, "tiles", w).literals.nbytes for w in parts),
        }
    return result


@torch.inference_mode(False)
@torch.no_grad()
def switch_attention(api, model, to_rust, *, vectorized=False):
    mod = importlib.import_module(api.__name__ + ".qkv")
    if to_rust:
        dev = qkv_modules(model)[0].packed.low.device
        ops = mod.select_extra(model, dev)
        mod.convert(
            ops,
            mod.qualify(dev, projections=True, vectorized=vectorized),
            mod.Projection,
            vectorized=vectorized,
        )
        return
    for _, op in attention_modules(api, model):
        ev.check(type(op.packed) is mod.Projection, "Expected Rust attention tiles")
        raw = op.packed.restore()
        packed = api.lossless.encode(raw)
        api.lanes.transform(packed)
        if not torch.equal(
            raw.view(torch.int16), api.kernels.unpack(packed).view(torch.int16)
        ):
            raise RuntimeError("Attention rollback changed a BF16 value")
        op.packed = packed
        op._storage = op._signature()


@torch.inference_mode(False)
@torch.no_grad()
def repack_attention(api, model, extra, vectorized):
    mod = importlib.import_module(api.__name__ + ".qkv")
    ops = (
        [op for _, op in attention_modules(api, model)] if extra else qkv_modules(model)
    )
    kind = mod.Projection if extra else mod.QKV
    ev.check(
        len(ops) == (80 if extra else 30)
        and all(
            type(op.packed) is kind
            and op.packed.tiles.vectorized is not vectorized
            and op._signature() == op._storage
            for op in ops
        ),
        "Invalid source attention tiles",
    )
    binding = mod.qualify(
        ops[0].packed.low.device, projections=True, vectorized=vectorized
    )
    mod.convert(ops, binding, kind, vectorized=vectorized)


def vector_counts(api, model):
    return {
        "qkv": sum(op.packed.tiles.vectorized for op in qkv_modules(model)),
        "extra": sum(
            op.packed.tiles.vectorized for _, op in attention_modules(api, model)
        ),
        "experts": sum(
            w.vectorized
            for layer in model.model.language_model.layers
            for w in (layer.mlp.experts.up, layer.mlp.experts.down)
        ),
    }


def verify(api, model, a, control):
    result = verify_weights.verify(api, model, a.root, a.private, lossless=True)
    study.equal(result, control["weights"], "Original model including experts")
    return ev.fingerprint(result)


def gate_layout(runner):
    if runner.gate_kv is None:
        return {"tables": 0, "bytes": 0, "side": 0}
    weights = list(runner.gate_kv._ops.values())
    return {
        "tables": len(weights),
        "bytes": runner.gate_kv_bytes,
        "side": sum(w.literals.nbytes for w in weights),
    }


def run(a):
    paired = a.paired_experts or a.vectors
    extended = a.attn_proj or paired
    gates = a.gate_kv or extended
    qkv_trial = a.head_qkv or gates
    path = a.folder / "experts.json"
    ev.check(not path.exists(), "Choose a new expert comparison folder")
    r.setup()
    a.profile = greedy_check.PROFILE
    previous = greedy_check.controls(a.records, a.prior, git=True)
    _, control, natural, plain = previous
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    builds = search_check.BUILDS
    data.update(
        build={p.name: study.experiment.check_build(p) for p in builds},
        profile=a.profile,
        baseline=plain["verified"],
        runs=[],
        study="vectors"
        if a.vectors
        else "paired-experts"
        if a.paired_experts
        else "attn-proj"
        if a.attn_proj
        else "gate-kv"
        if a.gate_kv
        else "head-qkv"
        if a.head_qkv
        else "wide"
        if a.wide
        else "storage",
        audit_method="B" if a.wide else "C",
    )
    api, rust, att, rms = [kernels.get_local_kernel(p / "build") for p in builds]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    model = accelerated.new_model(api, a, control, data)
    start_size = sizes(model)
    old = False
    old_qkv = False
    old_extra = False
    old_pair = False
    if extended:
        data["extra_native"] = attention_size(api, model)
    if qkv_trial:
        data["qkv_native"] = qkv_size(model)
    for i, key in enumerate(check.ORDER):
        experts, bits, depth = check.settings(key, a.wide, qkv_trial)
        conversion = 0
        move = (
            a.vectors
            and i > 0
            and check.has_extra(key) != check.has_extra(check.ORDER[i - 1])
        )
        if a.vectors:
            if i == 0 or check.uses_pairs(key) != check.uses_pairs(check.ORDER[i - 1]):
                t = r.clock()
                if i == 0:
                    api.model.interleave_experts_(model, rust_paired_experts=True)
                else:
                    repack_experts(api, model, True, vectorized=check.uses_pairs(key))
                old = old_pair = True
                conversion = (r.clock() - t) / 1e9
                accelerated.release()
        elif experts != old:
            t = r.clock()
            switch(api, model, experts)
            conversion = (r.clock() - t) / 1e9
            old = experts
            accelerated.release()
        if a.paired_experts and check.uses_pairs(key) != old_pair:
            t = r.clock()
            old_pair = check.uses_pairs(key)
            repack_experts(api, model, old_pair)
            conversion = (r.clock() - t) / 1e9
            accelerated.release()
        qkv_s = 0
        screen_bits = check.head_bits(key, gates) if qkv_trial else 5
        use_qkv = extended or check.rust_qkv(key)
        if qkv_trial and (use_qkv != old_qkv or move):
            t = r.clock()
            old_qkv = use_qkv
            if move:
                repack_attention(api, model, False, check.has_extra(key))
            else:
                switch_qkv(api, model, old_qkv)
            qkv_s = (r.clock() - t) / 1e9
            accelerated.release()
        extra_s = 0
        use_extra = a.vectors or check.has_extra(key)
        if extended and (use_extra != old_extra or move):
            t = r.clock()
            old_extra = use_extra
            if move:
                repack_attention(api, model, True, check.has_extra(key))
            else:
                switch_attention(api, model, old_extra)
            extra_s = (r.clock() - t) / 1e9
            accelerated.release()
        storage = sizes(model)
        if not experts:
            study.equal(storage, start_size, "Reversible expert packing")
        t = r.clock()
        draft = api.load_mtp(
            a.root,
            depth=depth,
            adaptive=True,
            binary=rust,
            projection_bits=bits,
        )
        row = {
            "run": i,
            "method": key,
            "depth": depth,
            "switch_s": conversion,
            "storage": storage,
            "projection_bits": bits,
            "draft_bytes": draft.nbytes,
            "draft_s": (r.clock() - t) / 1e9,
            "packed_layers": sum(
                isinstance(m, rust.DraftVector) for m in draft.network.modules()
            ),
        }
        if a.vectors:
            row["vectors"] = vector_counts(api, model)
            check.check_vectors(row, key)
        if paired:
            row["pair_counts"] = paired_counts(model, old_pair)
        if qkv_trial:
            row.update(qkv_s=qkv_s, qkv=qkv_size(model), screen_bits=screen_bits)
        if extended:
            row.update(extra_s=extra_s, extra=attention_size(api, model))
        print("starting", i, key, storage, row["draft_bytes"], flush=True)
        t = r.clock()
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                draft=draft,
                screen_head=True,
                screen_bits=screen_bits,
                rust_gate_kv=paired or (gates and check.has_gate_kv(key)),
                retain_prefill=a.wide or qkv_trial,
                capacity=2048,
            ) as runner,
        ):
            row["capture_s"] = (r.clock() - t) / 1e9
            if gates:
                row["gate_kv"] = gate_layout(runner)
            row["index_bytes"] = runner.head.index.nbytes
            row["prefill_bytes"] = runner.prefill_bytes
            row["traces_sha256"], row["greedy_traces"] = block_run.traces(
                runner, tok, control, depth
            )
            row["draft_us"] = block_run.graph_us(runner.predictor)
            row["before"] = r.hardware()
            row["public"] = accelerated.public(
                runner, depth, tok, a.public, plain["public"]["samples"]
            )
            row["after"] = r.hardware()
        del runner, draft
        accelerated.release()
        data["runs"].append(row)
        print(
            "completed",
            i,
            key,
            search_check.aggregate(row["public"]["samples"]),
            flush=True,
        )
    # Source scans and natural-answer tests follow the complete crossover.
    # No diagnostic metadata or event calls on the live decoding path.
    if a.vectors:
        switch_attention(api, model, False)
    if extended:
        study.equal(
            attention_size(api, model), data["extra_native"], "Attention rollback"
        )
        switch_qkv(api, model, False)
    if old:
        switch(api, model, False)
        study.equal(sizes(model), start_size, "Reversible expert packing")
    if qkv_trial:
        study.equal(qkv_size(model), data["qkv_native"], "Reversible QKV storage")
    data["weights_native"] = verify(api, model, a, control)
    if paired:
        api.model.interleave_experts_(
            model, rust_paired_experts=True, rust_vector_experts=a.vectors
        )
        study.equal(
            paired_counts(model, True),
            data["runs"][2]["pair_counts"],
            "Paired conversion",
        )
    else:
        switch(api, model, True)
    if qkv_trial:
        switch_qkv(api, model, True, vectorized=a.vectors)
        study.equal(qkv_size(model), data["runs"][2]["qkv"], "Reconverted QKV storage")
    if extended:
        switch_attention(api, model, True, vectorized=a.vectors)
        study.equal(
            attention_size(api, model),
            data["runs"][2]["extra"],
            "Attention reconversion",
        )
    study.equal(
        sizes(model),
        data["runs"][2 if qkv_trial else 1]["storage"],
        "Reconverted storage",
    )
    if a.vectors:
        study.equal(
            vector_counts(api, model), data["runs"][2]["vectors"], "Vector conversion"
        )
    _, bits, depth = check.settings(data["audit_method"], a.wide, qkv_trial)
    draft = api.load_mtp(
        a.root,
        depth=depth,
        adaptive=True,
        binary=rust,
        projection_bits=bits,
    )
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=True,
            screen_bits=4 if qkv_trial else 5,
            rust_gate_kv=gates,
            retain_prefill=a.wide or qkv_trial,
            capacity=2048,
        ) as runner,
    ):
        if gates:
            study.equal(
                gate_layout(runner),
                data["runs"][2]["gate_kv"],
                "gate/KV reconstruction",
            )
        data["audit"] = block_run.audit(runner, tok, control, natural, plain, depth)
    del runner, draft
    accelerated.release()
    data["weights_rust"] = verify(api, model, a, control)
    data["verified"] = ev.fingerprint(data)
    check.analyze(
        data,
        *previous,
        git=True,
        wide=a.wide,
        head_qkv=a.head_qkv,
        gate_kv=a.gate_kv,
        attn_proj=a.attn_proj,
        paired_experts=a.paired_experts,
        vectors=a.vectors,
    )
    r.save(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "records", "private", "prior", "public", "folder"):
        parser.add_argument(key, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--vectors",
        action="store_true",
        help="Compare vector reads for attention and paired experts",
    )
    group.add_argument(
        "--paired-experts",
        action="store_true",
        help="Share escape words across 128 weights with and without joint attention projections",
    )
    group.add_argument(
        "--attn-proj",
        action="store_true",
        help="Compare QKV+Z, sparse queries and attention output projections with both gate layouts",
    )
    group.add_argument(
        "--gate-kv",
        action="store_true",
        help="Compare the Rust gates and attention K/V with and without QKV",
    )
    group.add_argument(
        "--head-qkv",
        action="store_true",
        help="Compare W4 screening and lossless QKV tiles",
    )
    group.add_argument(
        "--wide",
        action="store_true",
        help="Compare five and seven MTP proposals at two Q/O precisions",
    )
    run(parser.parse_args())
