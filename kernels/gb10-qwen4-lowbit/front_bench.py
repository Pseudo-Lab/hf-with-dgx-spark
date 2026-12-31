"""Replay real Qwen4 expert routes, excluding observation and hashing from timing."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer
from transformers.integrations.moe import _unsort

import accuracy
import evidence as ev
import front_check as audit
import record as r
import study
import summarize


def same(a, b):
    ev.check(
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(accuracy.bits(a), accuracy.bits(b)),
        "Changed BF16 word",
    )


def sample(label, fn, digest):
    shots = []
    for i in range(audit.ROUNDS):
        for mode in audit.order(i):
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            start = r.clock()
            result = fn(mode == "rust")
            elapsed = (r.clock() - start) / 1e6
            peak = torch.cuda.max_memory_allocated() - used
            del result
            shots.append({"method": mode, "ms": elapsed, "peak_bytes": peak})
    return {"phase": label, "output": digest, "shots": shots}


def projection(front, ops, number, plan, w, x, y):
    # Use the same preallocated destination in both paths. Only the rows
    # assigned to this queue are live. Leave all other rows cleared.
    offsets, jobs, sizes, short, long = plan
    _, m, k = w.shape
    out = torch.zeros_like(y)
    count = sizes[number]
    wide = number == 4
    fn = ops._long if wide else ops._medium
    width = long if wide else short

    def tile(use):
        if use:
            ev.check(front.group(number, x, w, plan, out), "Missing grouped product")
        else:
            fn[(m // 64, count)](
                x,
                *ops._args(w),
                offsets,
                jobs[number],
                out,
                m,
                k,
                *ops._format(w),
                64,
                width,
                num_warps=2 if wide else 4,
                num_stages=2 if wide else 1,
            )

    tile(False)
    truth = out.clone()
    out.zero_()
    tile(True)
    same(out, truth)
    return sample(audit.QUEUES[number - 2], tile, accuracy.checksum(out))


def fanout_and_mix(front, binding, x, idx, weights, products):
    def pair(use):
        if use:
            gathered, inv = front._fanout(binding, x, idx)
            return gathered, front._reduce(binding, products, weights, inv)
        gathered = x[idx // 8]
        mixed = (
            _unsort(products, idx).view(x.size(0), 8, 2048) * weights.unsqueeze(-1)
        ).sum(1)
        return gathered, mixed

    a, b = pair(False)
    c, d = pair(True)
    same(a, c)
    same(b, d)
    digest = accuracy.checksum(b)
    del a, b, c, d
    return sample("fanout_mix", pair, digest)


def replay(api, binding, layer, index, inputs):
    x, ids, weights = inputs
    n = x.size(0)
    front = api.front
    ops = api.kernels
    hist = torch.bincount(ids.flatten(), minlength=256).tolist()
    phases = []
    with front.active(binding, ids[:, 0].view(1, n)):

        def full(use):
            with front.active(binding if use else None, ids[:, 0].view(1, n)):
                return layer(x, ids, weights)

        a = full(False)
        with front.observe() as hits:
            b = full(True)
        same(a, b)
        phases.append(sample("experts", full, accuracy.checksum(a)))
        del a, b
        if n <= 8192:
            idx, plan = ops.schedule(ids)

            def product(incoming, w, up):
                with front.active(None, ids):
                    expected = ops.grouped(incoming, w, plan)
                current = ops.grouped(incoming, w, plan)
                same(expected, current)
                for j in (2, 4) if up else (3,):
                    if plan[2][j]:
                        phases.append(
                            projection(front, ops, j, plan, w, incoming, current)
                        )
                return current
        else:
            labels, idx = ids.flatten().sort()
            count = torch.histc(labels.int(), bins=256, min=0, max=255)
            offs = count.cumsum(0, dtype=torch.int32)

            def product(incoming, w, up):
                return torch.nn.functional.grouped_mm(
                    incoming, ops.unpack(w).transpose(1, 2), offs=offs
                )

        z = product(x[idx // 8], layer.up, True)
        g, v = z.chunk(2, dim=-1)
        y = layer.act_fn(g) * v
        del g, v, z
        products = product(y, layer.down, False)
        del y
        phases.append(fanout_and_mix(front, binding, x, idx, weights, products))

    print("expert", n, index, hits, flush=True)
    return {
        "layer": index,
        "histogram": hist,
        "calls": hits,
        "inputs": [accuracy.checksum(t) for t in inputs],
        "phases": phases,
    }


def capture(model, prompt, modules):
    # No decoder hooks or request data in the package. This one offline
    # forward saves four standard layer inputs and removes the observers.
    values = {}

    def snapshot(i):
        def save(module, args):
            values[i] = tuple(t.clone() for t in args)

        return save

    with ExitStack() as stack:
        for i, module in modules.items():
            stack.enter_context(module.register_forward_pre_hook(snapshot(i)))
        out = model(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            use_cache=True,
            logits_to_keep=1,
        )
    del out
    ev.check(list(values) == list(audit.LAYERS), "Missing real layer inputs")
    return values


def measure(api, att, model, tok):
    seed = accuracy.corpus(tok)
    ev.check(len(seed) == 297193, "Unexpected WikiText-2 length")
    stream = torch.tensor(seed, dtype=torch.long, device="cuda")
    binding = api.front.qualify(stream.device)
    ev.check(binding is not None, "No qualified Rust expert prefill")
    modules = {
        i: model.model.language_model.layers[i].mlp.experts for i in audit.LAYERS
    }
    with att.optimize(model, packed_linear=api.PackedLinear):
        for offset, n in audit.SLICES:
            prompt = stream[offset : offset + n].view(1, n)
            values = capture(model, prompt, modules)
            tests = [
                replay(api, binding, layer, i, values.pop(i))
                for i, layer in modules.items()
            ]
            yield {
                "offset": offset,
                "length": n,
                "prompt": accuracy.checksum(prompt),
                "layers": tests,
            }


def main(args):
    if args.output.exists():
        raise ValueError("Use a new measurement file")
    r.setup()
    control = ev.read(args.records / "lossless-plus.json")
    data = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(audit.SOURCES)]
    )
    data["build"] = {
        p.name: study.experiment.check_build(p) for p in (ev.HERE, summarize.ATTN)
    }
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    att = study.experiment.kernel()
    model = api.load_lossless(args.root, dense="extended")
    api.prepare_(model)
    with torch.inference_mode():
        data["cases"] = list(measure(api, att, model, tok))
    data["verified"] = ev.fingerprint(data)
    audit.validate(data, control, git=True)
    r.save(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    main(p.parse_args())
