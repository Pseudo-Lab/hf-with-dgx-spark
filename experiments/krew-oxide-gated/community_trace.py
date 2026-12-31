"""Separate RMS reduction order from BF16 rounding on unmodified Qwen4 inputs.

The observer compares three methods off the critical path. Rerun each method
alone with its own cache to detect propagation to the logits and greedy IDs.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import community_probe as probe

require = probe.require
stamp = probe.layer.stamp
FIELDS = (
    "rows",
    "rstd",
    "ulp_max",
    "torch_vs_four",
    "ordinary_vs_eight",
    "normalized",
    "weighted",
    "gated",
    "recreated_weighted",
    "recreated_gated",
    "ordered",
    "torch_vs_target",
    "outside_changed_rows",
)
STEPS = 128
HEADS = 32
WIDTH = 128


def grouped(torch, xf2, width):
    # Sequential sum per lane, then the active half of each XOR butterfly.
    # 16 lanes for 8 BF16 values per lane, 32 lanes for 4. Empty lanes
    # outside this range contribute zero, including in the cross-warp sum.
    columns = xf2.view(-1, WIDTH // width, width).unbind(-1)
    total = columns[0]
    for column in columns[1:]:
        total = total + column
    while total.shape[1] > 1:
        a, b = total.chunk(2, dim=1)
        total = a + b
    return torch.rsqrt(total * (1 / WIDTH) + 1e-6)


def measure(torch, mod, x, g, w, target):
    # Analyze identical inputs. None of the alternate values feed the model.
    require(
        x.ndim == 2
        and x.shape[1] == WIDTH
        and x.shape == g.shape == target.shape
        and w.shape == (WIDTH,)
        and all(
            t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (x, w)
        ),
        "Expected aligned, vectorizable BF16 rows",
    )
    y, inv = mod.torch_ops.rms_norm_forward(x, w, 1e-6, 0.0, "llama")
    require(
        y.data_ptr() % 16 == 0 and inv.dtype == torch.float32, "Unexpected inverse RMS"
    )
    inv = inv[:, None]
    xf = x.float()
    sq = xf.square()
    ref_inv = torch.rsqrt(sq.mean(-1, keepdim=True) + 1e-6)
    ref_norm = (xf * ref_inv).bfloat16()
    test_norm = (xf * inv).bfloat16()
    ref_weight = w * ref_norm
    test_weight = w * test_norm
    sigmoid = g.float().sigmoid()
    composed = (y * sigmoid).bfloat16()
    ordered = mod.rms_norm_gated_gb10(x, g, w)

    def diff(a, b):
        return a.view(torch.int16) != b.view(torch.int16)

    def delta(a, b):
        return a.view(torch.int32) != b.view(torch.int32)

    offset = (ref_inv.view(torch.int32) - inv.view(torch.int32)).abs()
    changed = diff(composed, target)
    values = (
        torch.full((), x.size(0), device=x.device, dtype=torch.long),
        offset.ne(0).sum(),
        offset.amax().long(),
        delta(ref_inv, grouped(torch, sq, 4)).sum(),
        delta(inv, grouped(torch, sq, 8)).sum(),
        diff(test_norm, ref_norm).sum(),
        diff(y, ref_weight).sum(),
        changed.sum(),
        diff(y, test_weight).sum(),
        diff(composed, (test_weight * sigmoid).bfloat16()).sum(),
        diff(ordered, target).sum(),
        diff((ref_weight * sigmoid).bfloat16(), target).sum(),
        (changed & (offset == 0)).sum(),
    )
    return torch.stack(values), composed


def summarize(lines):
    return {
        key: (max if key == "ulp_max" else sum)(col)
        for key, col in zip(FIELDS, zip(*lines, strict=True), strict=True)
    }


def synthetic(torch, mod):
    import contract

    def digest(t):
        return hashlib.sha256(
            t.contiguous().view(torch.uint8).cpu().numpy()
        ).hexdigest()

    torch.manual_seed(9102)
    samples = []
    for n in contract.ROWS:
        x, g, w = contract.sample(n)
        want = contract.reference(x, g, w)
        data, y = measure(torch, mod, x, g, w, want)
        stats = dict(zip(FIELDS, data.tolist(), strict=True))
        item = {
            "rows": n,
            "input": stamp([digest(t) for t in (x, g, w)]),
            "expected": digest(want),
            "ordinary": digest(y),
            "mismatches": stats["gated"],
        }
        samples.append({"case": item, "counts": stats})
    print(
        "same-input synthetic",
        summarize([list(s["counts"].values()) for s in samples]),
        flush=True,
    )
    return samples


@contextmanager
def observe(torch, mod, norms, prompt, report):
    measurements = []

    def hook(layer, args, out):
        i = len(measurements)
        require(
            norms[i % len(norms)] is layer
            and len(args) == 2
            and args[0].size(0) == (prompt if i < len(norms) else 1) * HEADS,
            "Changed input, layer order or call signature",
        )
        data, _ = measure(torch, mod, *args, layer.weight, out)
        measurements.append(data)

    with ExitStack() as stack:
        for layer in norms:
            stack.callback(layer.register_forward_hook(hook).remove)
        yield
    n = len(norms)
    require(len(measurements) == n * STEPS, "Incomplete observation")
    values = torch.stack(measurements).cpu().tolist()
    # Publish layer and step marginals plus the sparse per-call gate changes.
    report.update(
        calls=len(values),
        total=summarize(values),
        prefill=summarize(values[:n]),
        decode=summarize(values[n:]),
        per_layer=[summarize(values[j::n]) for j in range(n)],
        gated_by_call=[
            [i // n, i % n, row[FIELDS.index("gated")]]
            for i, row in enumerate(values)
            if row[FIELDS.index("gated")]
        ],
    )
    print("same-input model", report["total"], flush=True)


@contextmanager
def composed_only(norms, mod):
    calls = []

    def ordinary(layer):
        def forward(hidden_states, gate):
            require(norms[len(calls) % len(norms)] is layer, "Unexpected layer")
            calls.append(1)
            y = mod.rms_norm(
                hidden_states, layer.weight, 1e-6, casting_mode="llama", in_place=False
            )
            return (y * gate.float().sigmoid()).bfloat16()

        return forward

    with ExitStack() as stack:
        for n in norms:
            stack.enter_context(patch.object(n, "forward", ordinary(n)))
        yield calls


@contextmanager
def ordered_only(norms, mod, kernels):
    selected = kernels.LayerRepository(
        probe.REPO,
        version=1,
        layer_name=probe.layer.LAYER,
        trust_remote_code=[probe.REPO],
    )
    namespace = mod.gated_gb10
    calls = []
    launch = namespace._launch

    def count(*args):
        calls.append(1)
        return launch(*args)

    def reject():
        raise RuntimeError("Rebuilt sigmoid table during inference")

    with (
        probe.layer.mapping(norms, selected, mod),
        patch.object(namespace, "_launch", count),
        patch.object(namespace, "prepare", reject),
    ):
        yield calls


def run(record, source, x):
    ids, raw, scores, cache = record.native(source, x, STEPS, fixed=True, inspect=True)
    state = record.cache_stamp(record.cached(cache), x.input_ids.size(1) + STEPS - 1)
    return record.describe(ids, raw, scores, state), raw


def compare(torch, baseline, trial, calls):
    truth, raw = baseline
    got, other = trial
    mismatches = (raw.view(torch.int32) != other.view(torch.int32)).sum(-1).tolist()
    ids = [
        i
        for i, (a, b) in enumerate(zip(truth["output"], got["output"], strict=True))
        if a != b
    ]
    prefix = ids[0] + 1 if ids else STEPS
    return {
        "calls": len(calls),
        "trace": got,
        "changed_ids": ids,
        "changed_logits_by_step": mismatches,
        "same_input_steps": prefix,
        "changed_logits_same_input": sum(mismatches[:prefix]),
        "changed_cache": [
            key for key, state in truth["cache"].items() if state != got["cache"][key]
        ],
    }


def real(torch, mod, kernels, root, packages):
    sys.path.insert(0, str(packages / "gb10-qwen4-lowbit"))
    import record
    from transformers import AutoTokenizer

    record.setup()
    reference = record.REPORT / "reference.json"
    truth = json.loads(reference.read_text())
    source = record.b.load_model(root)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    layers = source.model.language_model.layers
    norms = [m.linear_attn.norm for m in layers if hasattr(m, "linear_attn")]
    require(
        len(layers) == 40
        and len(norms) == 30
        and all(
            n.activation == "sigmoid" and n.variance_epsilon == 1e-6 for n in norms
        ),
        "Wrong Qwen4 configuration",
    )
    saved = [n.forward for n in norms]
    cases = {}
    for name, x in record.inputs(tok).items():
        print(name, flush=True)
        counts = {}
        length = x.input_ids.size(1)
        with observe(torch, mod, norms, length, counts):
            baseline = run(record, source, x)
        require(
            baseline[0] == truth["traces"][name], "Fresh observed reference diverged"
        )
        row = {"prompt": length, "original": stamp(baseline[0]), "counts": counts}
        for label, scope in (
            ("ordinary", composed_only(norms, mod)),
            ("ordered", ordered_only(norms, mod, kernels)),
        ):
            with scope as calls:
                trial = run(record, source, x)
            result = compare(torch, baseline, trial, calls)
            print(
                label,
                len(calls),
                "logits",
                result["changed_logits_same_input"],
                "ids",
                len(result["changed_ids"]),
                "cache",
                result["changed_cache"],
                flush=True,
            )
            require(
                saved == [n.forward for n in norms]
                and len(calls) == len(norms) * STEPS,
                "Incomplete dispatch or restoration",
            )
            if label == "ordered":
                require(trial[0] == baseline[0], "Ordered path changed full outputs")
            row[label] = result
            del trial
        cases[name] = row
        del baseline
    return {
        "cases": cases,
        "model": record.b.MODEL,
        "model_revision": record.b.REVISION,
        "reference": probe.digest(reference),
        "runner": probe.digest(Path(record.__file__)),
        "kernels": kernels.__version__,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
    }


def main(a):
    require(not a.out.exists(), "Select a new file")
    with tempfile.TemporaryDirectory() as tmp:
        target, meta = probe.stage(a.folder, tmp)
        import kernels
        import torch

        mod = kernels.get_kernel(probe.REPO, version=1, trust_remote_code=[probe.REPO])
        require(
            Path(mod.__file__).resolve() == target / "__init__.py" and meta["gated"],
            "Unexpected package",
        )
        mod.prepare_gated_gb10()
        with torch.inference_mode():
            meta["synthetic"] = synthetic(torch, mod)
            meta["model"] = real(torch, mod, kernels, a.model, a.packages.resolve())
        meta["probe"] = probe.digest(Path(__file__))
        meta["verified"] = stamp(meta)
        with a.out.open("x") as f:
            json.dump(meta, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--packages", type=Path, default=probe.ROOT / "kernels")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
