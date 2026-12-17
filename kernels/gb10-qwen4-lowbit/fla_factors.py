"""Factor a real FLA gate using its own returned reciprocal RMS on identical BF16 inputs."""

import argparse
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import torch
import triton
import triton.language as tl
from transformers import AutoTokenizer

import evidence as ev
import fla_check
import fla_factors_check as check
import fla_package
import fla_run
import record as r
import retrieval_check
import search_check
import study


@triton.jit
def _sigmoid(G, Out, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(G + offsets).to(tl.float32)
    tl.store(Out + offsets, tl.sigmoid(v))


def compare(layer, x, g, output, lowlevel):
    # Collect the normalizer actually used by the public FLA build (including
    # its reduction order), without patching or rebuilding upstream code.
    y, _, rstd, _ = lowlevel(
        x.contiguous(),
        g.contiguous(),
        layer.weight,
        None,
        activation=layer.activation,
        eps=layer.variance_epsilon,
        is_rms_norm=True,
    )
    ev.check(
        y.shape == output.shape == g.shape
        and y.dtype == output.dtype == torch.bfloat16
        and g.numel() % 256 == 0
        and rstd.dtype == torch.float32
        and rstd.shape == x.shape[:1],
        "Wrong FLA metadata",
    )
    v = x.float()
    ref_std = torch.rsqrt(v.square().mean(-1) + layer.variance_epsilon)
    ref_gate = g.float().sigmoid()
    tri_gate = torch.empty(g.shape, dtype=torch.float32, device=g.device)
    _sigmoid[(g.numel() // 256,)](g.contiguous(), tri_gate, 256, num_warps=4)
    candidates = check.factorial(
        v, rstd, ref_std, layer.weight.float(), tri_gate, ref_gate
    )

    def difference(a, b, dtype=torch.int16):
        return (a.view(dtype) != b.view(dtype)).sum()

    total = [
        difference(y, output),
        difference(ref_std, rstd, torch.int32),
        difference(ref_gate, tri_gate, torch.int32),
    ]
    for z in candidates:
        total.extend((difference(z, output), difference(z, y)))
    return torch.stack(total)


def probe(a, tok, fla, ref):
    lowlevel = import_module(fla.layers.rms_norm_gated.__module__).layer_norm_gated_fwd
    model = r.b.load_model(a.root)
    layers = model.model.language_model.layers
    norms = [m.linear_attn.norm for m in layers if m.layer_type == "linear_attention"]
    ev.check(len(layers) == 40 and len(norms) == 30, "Expected the complete decoder")
    records = {}
    for key, inputs in r.inputs(tok).items():
        n = inputs.input_ids.size(1)
        statistics = []

        def hook(layer, args, output, n=n, stats=statistics):
            x, g = args
            step, ix = divmod(len(stats), 30)
            ev.check(
                norms[ix] is layer
                and x.shape == g.shape == ((n if step == 0 else 1) * 32, 128)
                and layer.activation == "sigmoid"
                and layer.variance_epsilon == 1.0e-6,
                "Unexpected gate order",
            )
            stats.append(compare(layer, x, g, output, lowlevel))

        with ExitStack() as stack:
            for m in norms:
                stack.callback(m.register_forward_hook(hook).remove)
            result, _ = fla_run.native(model, inputs)
        study.equal(result, ref["traces"][key], "BF16 factors probe")
        data = torch.stack(statistics).view(128, 30, 35)
        records[key] = {
            "trace": ev.fingerprint(result),
            "by_layer": data.sum(0).tolist(),
            "by_step": data.sum(1).tolist(),
        }
        print(key, data.sum((0, 1)).tolist(), flush=True)
    return records


def run(a):
    import kernels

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
    dest = a.out / "factors.json"
    ev.check(not dest.exists(), "Use a new output path")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        pin=fla_package.PINS,
        control=trace["verified"],
        cases=probe(a, tok, fla, ref),
    )
    data["verified"] = ev.fingerprint(data)
    r.save(dest.with_suffix(".pending"), data)
    check.audit(data, trace, ref, git=True)
    dest.with_suffix(".pending").replace(dest)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "packages", "records", "panel", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
