"""Check original and corrected masked final tiles on SDPA and two Qwen4 models."""

import argparse
import hashlib
import importlib
import subprocess
from pathlib import Path
from unittest.mock import patch

import accuracy
import dash_run as dash
import evidence as ev
import expert_rows_run as core
import qsa_zero_check as check
import record as r
import retrieval_check
import search_check
import study
import torch
from cuda.bindings import driver as cu
from transformers import AutoTokenizer


def sample(n, mode):
    q, k, v = [
        torch.randn(1, n, h, 256, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        for h in (16, 2, 2)
    ]
    bits = torch.randint(
        -(2**31), 2**31, (n, (n + 127) // 128), dtype=torch.int32, device="cuda"
    )
    if mode == "empty":
        bits.zero_()
    elif mode in (
        "sparse",
        "tiny",
        "signed",
        "min",
        "vneg",
        "uniform",
        "min2",
        "tiny2",
    ):
        # Average empty fraction near the middle blocks, with mixed nonempty blocks.
        shape = ((n + 31) // 32, (n + 127) // 128, 4)
        panel = torch.rand(shape, device="cuda") >= 0.33
        mask = (
            panel.int() * 255 << (torch.arange(4, device="cuda", dtype=torch.int32) * 8)
        ).sum(-1, dtype=torch.int32)
        bits.bitwise_and_(mask.repeat_interleave(32, dim=0)[:n])
        bits[:, 0] |= 1
        if mode == "tiny":
            v[..., 1::2] *= 2.0**-126
            v[..., ::2] *= 2.0**-132
        if mode in ("uniform", "min", "min2", "vneg"):
            if mode == "uniform":
                q.zero_()
            v *= 2.0**-133
            if mode == "min":
                v.fill_(-(2.0**-133))
            if mode == "min2":
                v.copy_(
                    (
                        torch.randint_like(v, dtype=torch.int32, low=-1, high=2).float()
                        * 2.0**-133
                    ).bfloat16()
                )
            if mode == "vneg":
                v.copy_(-v.abs())
        if mode == "tiny2":
            v *= 2**-127
        if mode == "signed":
            v[..., ::3] = -0.0
            v[..., ::2] = 0.0
            v[:, :, ::9, 1::4] *= 2.0**-130
    elif mode == "negative":
        v[:, 0].fill_(-0.0)
        q[:, 0].mul_(2**-108)
        v[:, 1, :, 1::2] *= 2**-121
        bits[:, -1].fill_(-1)
    elif mode == "step":
        q[:, :, :5].mul_(31)
        k[:, :, 128::17].mul_(10)
        v[:, :, ::2].mul_(-8)
        bits[::9].zero_()
    else:
        if n > 4096:
            for _ in range(2):
                bits.bitwise_and_(torch.randint_like(bits, -(2**31), 2**31))
        bits[:, 0] |= 1
    return q, k, v, bits


def previous(member):
    path = f"{check.OLD}:{check.PTX}"
    data = subprocess.check_output(["git", "show", path], cwd=ev.ROOT)
    ev.check(
        hashlib.sha256(data).hexdigest() == check.OLD_PTX, "Old PTX fingerprint changed"
    )
    mod = member._checked(cu.cuModuleLoadData(data + b"\0"))
    return mod, {
        k: member._checked(cu.cuModuleGetFunction(mod, k.encode())) for k in check.NAMES
    }


def compare(ref, y):
    a, b = ref.view(torch.int16), y.view(torch.int16)
    mismatch = a != b
    last = ((a.size(1) - 1) // 128) * 128
    n = int(mismatch.sum())
    ev.check(
        not (mismatch & ((a != 0) | (b != -32768))).any(),
        "Unexpected sign or magnitude",
    )
    ev.check(not mismatch[:, last:].any(), "Computed final tile changed")
    return {"mismatches": n, "digest": r.checksum(y)}


def synthetic(att):
    p = att.integration.prompt
    passage = importlib.import_module(".passage", att.__name__)
    member = p.membership
    device = torch.device("cuda:0")
    torch.zeros(1, device=device)
    fixed = member._loaded(device)
    mod, old = previous(member)
    runs = []
    try:
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(check.SEED)
            for n, mode in check.CASES:
                q, k, v, bits = sample(n, mode)
                mask = member.Membership(bits)
                ev.check(
                    passage.eligible(q, k, v, mask),
                    "Ineligible reference attention",
                )
                ref = passage.prefill(q, k, v, mask)
                if n <= 4096:
                    full = torch.nn.functional.scaled_dot_product_attention(
                        q,
                        k.repeat_interleave(8, 1),
                        v.repeat_interleave(8, 1),
                        mask.expand(0, n, n),
                        scale=0.0625,
                    ).transpose(1, 2)
                    ev.check(
                        torch.equal(full.view(torch.int16), ref.view(torch.int16)),
                        "Tiled reference changed",
                    )
                    del full
                packed = p.prep(q, k, v, bits)
                m = packed[-1].size(1)
                out = q.new_empty(1, m, 16, 256)
                case = {
                    "length": n,
                    "mode": mode,
                    "input": [r.checksum(x) for x in (q, k, v, bits)],
                    "sdpa": r.checksum(ref),
                    "before": {},
                    "after": {},
                }
                for label, functions in (("before", old), ("after", fixed)):
                    for key in check.NAMES:
                        if key == "attend_tail":
                            cut = check.CUT
                            out[:, :cut].copy_(ref[:, :cut])
                            member._launch(
                                functions[key],
                                (m - cut) // 32,
                                128,
                                *packed,
                                out,
                                rows=16,
                                control=cut,
                            )
                        else:
                            member._launch(
                                functions[key], m // 32, 128, *packed, out, rows=16
                            )
                        case[label][key] = compare(ref, out[:, :n])
                        out.fill_(float("nan"))
                runs.append(case)
    finally:
        member._checked(cu.cuModuleUnload(mod))
    return runs


def measure(runner, att, key, stream, expected):
    start, digest = expected["input"]
    n = int(key)
    ids = stream[start : start + n]
    ev.check(ev.fingerprint(ids) == digest, "Changed held-out input")
    x = torch.tensor([ids], device="cuda", dtype=torch.int64)
    p = att.integration.prompt
    passage = importlib.import_module(".passage", att.__name__)
    inv = p.attend
    bits = []

    def capture(q, k, v, selection, *, layer=None):
        out = inv(q, k, v, selection, layer=layer)
        ev.check(out is not None and q.size(-2) == n, "Unexpected layer")
        index = check.LAYERS[len(bits)]
        ev.check(layer is None or layer == index, "Wrong layer")
        ref = passage.prefill(q, k, v, selection)
        with att.pipelined_qsa() as calls:
            tested = inv(q, k, v, selection, layer=layer)
        ev.check(calls == {"attend_prefetch": 1}, "Pipeline inactive")
        ev.check(
            all(
                torch.equal(t.view(torch.int16), ref.view(torch.int16))
                for t in (out, tested)
            ),
            "SDPA bit mismatch",
        )
        bits.append(
            {
                "layer": index,
                "sdpa": r.checksum(ref),
                "plain": r.checksum(out),
                "pipelined": r.checksum(tested),
            }
        )
        return out

    # Collect the reference only during the untimed operator audit. The two
    # autoregressive passes below are ordinary inference with no oracle.
    with att.rust_scan(), patch.object(p, "attend", capture):
        runner._front(x)
    proofs = {}
    for tag in ("plain", "pipelined"):
        with att.rust_scan() as scans, att.pipelined_qsa(tag == "pipelined") as calls:
            item = core.generate(runner, x, None, key)
        ev.check(
            scans == {"delta_scan": 30}
            and calls == ({"attend_prefetch": 10} if tag == "pipelined" else {}),
            "Unexpected graph",
        )
        ev.check(item["proof"] == expected["proof"], "Wrong model output")
        proofs[tag] = {"proof": item["proof"], "scan": dict(scans), "qsa": dict(calls)}
    print(
        n,
        len(bits),
        "layers with identical SDPA; both full generations agree",
        flush=True,
    )
    return {"input": expected["input"], "operators": bits, "passes": proofs}


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh output")
    refs, ctrl = check.references(a, a.profile)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        model_cache=refs[3],
        steps=check.prior.STEPS,
        settings=check.prior.settings(a.profile),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        cases={},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    api, _, att, rms = dash.modules()
    if a.profile == "channel4":
        d["boundary"] = synthetic(att)
        print("tested", check.boundary(d["boundary"]), flush=True)
        torch.cuda.empty_cache()
    if a.profile == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(path), refs[3], "Packed checkpoint")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        for key in check.PROMPTS:
            d["cases"][key] = measure(runner, att, key, stream, ctrl[key])
            r.save(pending, d)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, refs, ctrl, a.profile, True)
    r.save(pending, d)
    pending.rename(dest)
    print("verified", a.profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.prior.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
