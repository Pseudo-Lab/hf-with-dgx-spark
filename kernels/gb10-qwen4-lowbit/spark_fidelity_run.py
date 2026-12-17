"""Score the pinned short and long prompts. No HTTP server or third-party runner required."""

import argparse
import hashlib
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import record as r
import retrieval_check
import search_check
import spark_fidelity_check as check
import study


def evaluate(x, y, target):
    """FP64 log-softmax over every token. Keep raw BF16 zero signs separate."""
    ev.check(
        x.ndim == 2
        and x.shape == y.shape
        and target.shape == (len(x),)
        and x.dtype == y.dtype == torch.bfloat16
        and target.dtype == torch.int64,
        "Unexpected logits",
    )
    ev.check(
        bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),
        "Nonfinite BF16",
    )
    p = x.double().log_softmax(-1)
    q = p if x is y else y.double().log_softmax(-1)
    correct = y.argmax(-1) == target
    was = x.argmax(-1) == target
    distance = 0.0 if x is y else (p.exp() * (p - q)).sum().item()
    ev.check(distance >= -1e-8, "Unexpected KL sign")
    return {
        "kl": max(0.0, distance),
        "tv": 0.0 if x is y else (p.exp() - q.exp()).abs().sum().item() * 0.5,
        "different": 0
        if x is y
        else torch.count_nonzero(x.view(torch.int16) != y.view(torch.int16)).item(),
        "agree": int((x.argmax(-1) == y.argmax(-1)).sum()),
        "true": int(correct.sum()),
        "wins": int((~was & correct).sum()),
        "losses": int((was & ~correct).sum()),
        "nll": -q.gather(1, target[:, None]).sum().item(),
    }


def prefill(model, runner, x, modules):
    n = x.size(1)
    observed = []

    def retain(_model, _args, output):
        observed.append(output.last_hidden_state)

    counters = {}
    with ExitStack() as stack:
        stack.callback(model.model.register_forward_hook(retain).remove)
        if modules is not None:
            api, _, att, _ = modules
            counters = {
                k: stack.enter_context(ctx)
                for k, ctx in (
                    ("scan", att.rust_scan()),
                    ("delta", att.fused_delta_prepare()),
                    ("qsa", att.pipelined_qsa(skip_empty=True)),
                    ("join", api.fused_residual()),
                )
            }
        start = r.clock()
        if runner is None:
            result = model(
                input_ids=x,
                position_ids=torch.arange(n, device=x.device)[None, :],
                attention_mask=torch.ones_like(x),
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
        else:
            result = runner._front(x)
        elapsed = r.clock() - start
    (hidden,) = observed
    ev.check(
        hidden.shape == (1, n, 2048)
        and hidden.dtype == torch.bfloat16
        and result.logits.shape == (1, 1, ev.V)
        and torch.isfinite(hidden).all().item()
        and torch.isfinite(result.logits).all().item(),
        "Wrong full-model shape",
    )
    proof = {
        "hidden": r.checksum(hidden),
        "next": r.checksum(result.logits),
        "cache": r.cache_stamp(r.cached(result.cache), n),
    }
    check.proof(proof, n)
    return hidden[0], proof, elapsed, {k: dict(v) for k, v in counters.items()}


def score(head, hidden, prev, ids, file, native):
    total = {k: 0 for k in check.FIELDS}
    output = hashlib.sha256()
    source = hashlib.sha256()
    for j in range(check.SKIP, len(ids), check.BLOCK):
        stop = min(len(ids), j + check.BLOCK)
        part = slice(j - 1, stop - 1)
        y = head(hidden[part]).contiguous()
        ev.check(
            y.shape == (stop - j, ev.V) and y.dtype == torch.bfloat16,
            "Changed output projection",
        )
        if prev is not None:
            alt = head(prev[part]).contiguous()
            ev.check(
                torch.equal(alt.view(torch.int16), y.view(torch.int16)),
                "Different same-weight logits",
            )
            del alt
        raw = r.bits(y).cpu().numpy()
        output.update(raw)
        if native:
            raw.tofile(file)
            x = y
        else:
            raw = np.fromfile(file, dtype=np.uint8, count=y.numel() * 2)
            ev.check(raw.size == y.numel() * 2, "Missing baseline scores")
            x = torch.from_numpy(raw).view(torch.bfloat16).reshape_as(y).to(y.device)
        source.update(raw)
        item = evaluate(x, y, ids[j:stop])
        for key in total:
            total[key] += item[key]
        del x, y, raw
    if not native:
        ev.check(file.read(1) == b"", "Unexpected trailing bytes")
    return {
        **total,
        "logits": output.hexdigest(),
        "reference_logits": source.hexdigest(),
    }


def document(profile, model, runner, modules, meta, tokens, file):
    n = len(tokens)
    ids = torch.tensor([tokens], device="cuda", dtype=torch.int64)
    torch.cuda.reset_peak_memory_stats()
    prev = prior = before = None
    if profile in check.LOW:
        # The decoder installs the adapters on entry. Keep the unfused
        # same-weight control separate from the measured dispatch.
        with modules[0].fused_residual(False):
            prev, prior, before, _ = prefill(model, runner, ids, None)
    hidden, proof, elapsed, calls = prefill(model, runner, ids, modules)
    check.dispatch(profile, n, calls)
    if prev is not None:
        ev.check(
            proof == prior
            and torch.equal(prev.view(torch.int16), hidden.view(torch.int16)),
            "Different quantized prefill",
        )
    data = score(model.lm_head, hidden, prev, ids[0], file, profile == check.REF)
    return {
        "id": meta["id"],
        "count": n - check.SKIP,
        "elements": (n - check.SKIP) * ev.V,
        "proof": proof,
        "prior": prior,
        "prefill_ns": elapsed,
        "prior_ns": before,
        "calls": calls,
        "peak": torch.cuda.max_memory_allocated(),
        **data,
    }


def prepare(a, refs, tok):
    if a.profile == check.REF:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), refs[0]["traces"], "Native traces")
        return model, nullcontext(None), None
    packages = dash.modules()
    api, _, att, rms = packages
    if a.profile == check.EXACT:
        model = api.load_lossless(
            a.root, dense="extended", rust_pack=True, mapped_grams=True
        )
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        w = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(w), refs[3], "Packed checkpoint")
        model = api.load_cache(a.root, w)
        api.prepare_(model, rust_w3=a.profile == "ring-mid")
    return (
        model,
        api.decoder(model, att, rms=rms, **check.settings(a.profile)),
        packages,
    )


@torch.inference_mode()
def run(a):
    r.setup()
    profile = a.profile
    dest = a.folder / (profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Use a fresh output file")
    native = profile == check.REF
    base = None if native else ev.read(a.folder / "reference.json")
    refs = check.reference(a, profile)
    if not native:
        check.audit(base, check.REF, check.reference(a, check.REF), base, True)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    meta, work = check.inputs(tok, a.repo)
    check.manifest(meta)
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        profile=profile,
        inputs=meta,
        corpus=check.s.CORPUS,
        checkpoint=refs[3],
        settings=check.settings(profile),
        block=check.BLOCK,
        skip=check.SKIP,
        oracle=None if native else base["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        rows=[],
    )
    if native:
        a.scratch.mkdir(parents=True, exist_ok=False, mode=0o700)
    model, active, modules = prepare(a, refs, tok)
    # Adapters are installed once, counters are scoped per document.
    install = modules[0].fused_residual() if modules is not None else nullcontext()
    with install, active as runner:
        for i, (info, tokens) in enumerate(zip(meta, work, strict=True)):
            if len(tokens) > 2048:
                torch.cuda.empty_cache()
            with (a.scratch / f"oracle-{i:02d}.bf16").open(
                "xb" if native else "rb"
            ) as f:
                row = document(profile, model, runner, modules, info, tokens, f)
            data["rows"].append(row)
            r.save(pending, data)
            print(
                profile,
                i + 1,
                row["count"],
                row["true"],
                round(row["nll"] / row["count"], 6),
                row["different"],
                row["calls"] if i in (0, 46) else "",
                flush=True,
            )
            if not native:
                baseline = base["rows"][i]
                ev.check(
                    row["reference_logits"] == baseline["logits"], "Changed oracle file"
                )
                if profile == check.EXACT:
                    ev.check(
                        row["proof"] == baseline["proof"]
                        and row["different"] == 0
                        and row["nll"] == baseline["nll"],
                        "Mismatched lossless run",
                    )
    data["verified"] = ev.fingerprint(data)
    check.audit(data, profile, refs, data if native else base, True)
    r.save(pending, data)
    pending.rename(dest)
    print("verified", profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.ctrl.common.q.args(p)
    for name in ("root", "private", "repo", "folder", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
