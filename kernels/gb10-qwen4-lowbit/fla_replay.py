"""Force the same BF16 history through Qwen4 gate variants and time free decoding."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import evidence as ev
import fla_check
import fla_package
import fla_replay_check as check
import record as r
import retrieval_check
import search_check
import study


class History:
    """Return new scores. Transformers may keep the original tensor as raw logits."""

    def __init__(self, n, expected):
        self.n = n
        self.expected = expected

    def __call__(self, input_ids, scores):
        i = input_ids.shape[1] - self.n
        return torch.full_like(scores, -torch.inf).scatter_(
            1, self.expected[:, i : i + 1], 0.0
        )


def ablation(layer, hidden_states, gate, kind):
    v = hidden_states.float()
    norm = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + layer.variance_epsilon)
    if kind == "norm_only":
        norm = norm.bfloat16().float()
    scaled = norm * layer.weight.float()
    if kind == "weight_only":
        scaled = scaled.bfloat16().float()
    return (scaled * gate.float().sigmoid()).bfloat16()


def replay(model, inputs, expected):
    n = inputs.input_ids.size(1)
    cfg = r.q.greedy(model, 128)
    cfg.min_new_tokens = 128
    cfg.return_dict_in_generate = cfg.output_logits = True
    fixed = torch.tensor([expected], device=inputs.input_ids.device)
    out = model.generate(
        **inputs, generation_config=cfg, logits_processor=[History(n, fixed)]
    )
    fed = out.sequences[0, n:].tolist()
    ev.check(fed == expected, "Failed to force the BF16 history")
    raw = torch.cat(out.logits).view(128, -1).float()
    scores = raw.clone()
    scores[:, list(ev.EOS)] = -torch.inf
    greedy = scores.argmax(-1).tolist()
    state = r.cache_stamp(r.cached(out.cache), n + 127)
    # Output denotes the model's counterfactual greedy choice, not the forced ID.
    return r.describe(greedy, raw, scores, state), raw


def distance(a, b):
    changed = (a.view(torch.int32) != b.view(torch.int32)).sum(-1)
    # Probabilities are computed on raw logits, including the two EOS IDs.
    p, q = (torch.log_softmax(x.double(), dim=-1) for x in (a, b))
    return {
        "bits": changed.tolist(),
        "max_abs": (a - b).abs().amax(-1).tolist(),
        "tv": ((p.exp() - q.exp()).abs().sum(-1) * 0.5).tolist(),
        "kl": (p.exp() * (p - q)).sum(-1).tolist(),
    }


def bench(model, norms, inputs, reference, natural, rms, fla):
    def override(stack, arm):
        if arm == "torch":
            return
        if arm == "krew":
            fn = rms.layers.RMSNormGatedGB10.forward
        elif arm == "fla":
            fn = fla.layers.FusedRMSNormGated.forward
        else:

            def fn(layer, hidden_states, gate):
                return ablation(layer, hidden_states, gate, arm)

        for module in norms:
            stack.enter_context(patch.object(module, "forward", fn.__get__(module)))

    records = {}
    logits = {}
    for arm in check.VARIANTS:
        with ExitStack() as stack:
            override(stack, arm)
            records[arm], logits[arm] = replay(model, inputs, reference["output"])
        if arm in ("torch", "krew"):
            study.equal(records[arm], reference, "Forced BF16 control: " + arm)
        print("replayed", arm, records[arm]["raw_sha256"], flush=True)

    pairs = {k: distance(logits[a], logits[b]) for k, (a, b) in check.PAIRS.items()}
    del logits
    rows = []
    for i, arm in enumerate(fla_check.ARMS + fla_check.ARMS[::-1] + check.SCHEDULE):
        with ExitStack() as stack:
            override(stack, arm)
            ids, times = r.b.generate(model, inputs, check.STEPS)
        expected = natural if arm == "fla" else reference
        ev.check(ids == expected["output"][: check.STEPS], "Unstable free run")
        if i >= 6:
            rows.append(dict(arm=arm, ids=ids, **times))
    return {
        "history": reference["output"],
        "predictions": records,
        "distances": pairs,
        "free": rows,
    }


def run(a):
    import kernels

    dst = a.out / "replay.json"
    ev.check(not dst.exists(), "Expected a new replay")
    r.setup()
    fla_package.configure(a.packages)
    ref, _ = fla_check.prior(a.records, a.panel, True)
    trace = ev.read(a.out / "trace.json")
    fla_check.audit_trace(trace, ref, git=True)
    fla = kernels.get_kernel("kernels-community/fla", version=3, backend="cuda")
    ev.check(
        Path(fla.__file__).samefile(a.packages / "fla/build/torch-cuda/__init__.py"),
        "FLA revision",
    )
    rms = kernels.get_local_kernel(search_check.summarize.RMS / "build")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        pin=fla_package.PINS,
        control=trace["verified"],
        cases={},
    )
    model = r.b.load_model(a.root)
    layers = model.model.language_model.layers
    norms = [m.linear_attn.norm for m in layers if m.layer_type == "linear_attention"]
    ev.check(
        len(layers) == 40
        and len(norms) == 30
        and all(
            m.activation == "sigmoid" and m.variance_epsilon == 1e-6 for m in norms
        ),
        "Unexpected model",
    )
    ev.check(
        rms.single._plan(norms[0].weight.device) is not None, "GB10 preflight failed"
    )
    with patch.object(
        rms.single, "_reference", side_effect=RuntimeError("Unexpected eager fallback")
    ):
        for key, inputs in r.inputs(tok).items():
            data["cases"][key] = bench(
                model,
                norms,
                inputs,
                ref["traces"][key],
                trace["cases"][key]["trace"],
                rms,
                fla,
            )
            print("done", key, flush=True)
    data["verified"] = ev.fingerprint(data)
    r.save(dst.with_suffix(".pending"), data)
    check.audit(data, trace, ref, git=True)
    dst.with_suffix(".pending").replace(dst)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "packages", "records", "panel", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
