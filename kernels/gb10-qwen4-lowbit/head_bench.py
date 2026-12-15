"""Verify native BF16 winners before timing the isolated GB10 output projection.

A separate process writes the private inputs using head_inputs.py. All runs
reproduce the SHA-256 of every native reference logit before recording a time.
The optional peer must be an explicitly supplied, trusted local checkout.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import kernels
import torch
import torch.nn.functional as F
from safetensors import safe_open

import accuracy
import evidence as ev
import head_check as check
import record as r
import study
import summarize


def load_peer(path, weight):
    for name, digest in check.PEER.items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected peer source: " + name)
    sys.path.insert(0, str(path.resolve()))
    try:
        import exact_lm_head as other

        if (
            Path(other.__file__).resolve()
            != (path / "exact_lm_head/__init__.py").resolve()
        ):
            raise ValueError("Wrong module path for peer")
        return {
            "block_max": other.ExactLMHead(weight, mode="block_max", max_m=8),
            "bound_int8": other.ExactLMHead(weight, mode="bound_int8", max_m=8),
        }
    finally:
        sys.path.pop(0)


def maximum(rows):
    return rows.float().max(dim=-1, keepdim=True)


def individual(x, w):
    # Evaluate the exact shape that appears in unbatched greedy generation.
    return torch.cat([F.linear(row, w) for row in x.split(1)], 0)


def stress(x, logits, w):
    """Perturb only the test inputs. Leave the model weights untouched.

    For each activation, push the two highest scoring rows close enough
    that rounding can give the smaller token ID priority. The higher ID
    gets a small advantage in the unrounded dot product. A different row
    can still win. Report the observed number of ties.
    """
    val, ids = logits.float().topk(2)
    lo, hi = ids.sort(-1).values.T
    plane = w[hi].float() - w[lo].float()
    bias = (x.float() * plane).sum(-1, keepdim=True)
    margin = val[:, 0:1].abs() * 0.0007
    step = (margin - bias) / plane.square().sum(-1, keepdim=True).clamp_min(2.0**-60)
    return (x.float() + step * plane).bfloat16().contiguous()


def run_events(fns, inputs):
    # One graph per path. Each round uses the same twelve inputs. Rotate the
    # first method and reverse the order for the second half of the rounds.
    graphs = []
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for f in fns.values():
            for x in inputs[:2]:
                f(x)
    torch.cuda.current_stream().wait_stream(side)
    for f in fns.values():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            for x in inputs:
                f(x)
        graph.replay()
        graphs.append(graph)
    torch.cuda.synchronize()
    names = list(fns)
    result = {k: [] for k in names}
    pairs = []
    for i in range(check.ROUNDS):
        order = list(range(len(names)))
        offset = i % len(names)
        order = order[offset:] + order[:offset]
        if i >= check.ROUNDS // 2:
            order.reverse()
        for j in order:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[j].replay()
            b.record()
            pairs.append((names[j], a, b))
    torch.cuda.synchronize()
    for k, a, b in pairs:
        result[k].append(a.elapsed_time(b) * 1000 / len(inputs))
    return result


def bits(x):
    return x.contiguous().view(torch.int16)


def verify(xs, gold, d, api, packed, index, others):
    mismatch = {k: {"id": 0, "bf16_value": 0} for k in others}
    tied = 0
    kept = []
    overflow = 0
    for first in range(0, len(xs), d):
        end = min(first + d, len(xs))
        # Use overlapping inputs to keep the shape fixed for the last
        # three-row call. Count each logical position exactly once.
        take = slice(d - (end - first), None)
        x = xs[end - d : end]
        y = gold[end - d : end]
        base = maximum(y)
        dense = api.lanes.gemv(x, packed)
        if not torch.equal(bits(dense), bits(y)):
            raise RuntimeError("A full lossless logit changed")
        tied += int(((y == base.values).sum(-1)[take] > 1).sum())
        est, bound = index.filter(x)
        if not bool(
            (((est - bound).bfloat16() <= y) & (y <= (est + bound).bfloat16())).all()
        ):
            raise RuntimeError("Reference outside the screening bounds")
        shortlist, count = index.masked(x)
        selected = shortlist != -torch.inf
        if int(count) != int(selected.sum()) or not torch.equal(
            bits(shortlist[selected]), bits(y[selected])
        ):
            raise RuntimeError("Incorrect retained score or count")
        kept.extend(selected.sum(-1)[take].tolist())
        scores, approx = y.float(), shortlist.float()
        for fixed in (False, True):
            if fixed:
                scores[:, list(r.EOS)] = -torch.inf
                approx[:, list(r.EOS)] = -torch.inf
            if not torch.equal(scores.argmax(-1), approx.argmax(-1)):
                raise RuntimeError("Different greedy pick")
        for name, method in others.items():
            value, ids = method(x)
            if ids.shape != (d, 1) or value.shape != (d, 1):
                raise ValueError("Unexpected peer output shape")
            if name == "bound_int8":
                overflow += int(method.workspace.overflow_flags[:d][take].sum())
            # The external top-1 API returns FP32. Compare only after
            # conversion, without changing its own choice of winning row.
            mismatch[name]["id"] += int((ids[take] != base.indices[take]).sum())
            mismatch[name]["bf16_value"] += int(
                (
                    bits(value[take].bfloat16()) != bits(base.values[take].bfloat16())
                ).sum()
            )
    return {
        "tied_positions": tied,
        "kept": kept,
        "logits_checked": len(xs) * ev.V,
        "argmax_checks": 2 * len(xs),
        "peer_overflows": overflow,
        "differences": mismatch,
    }


@torch.inference_mode()
def benchmark(args):
    r.setup()
    if args.output.exists():
        raise ValueError("Choose a new record path")
    original = ev.read(args.records / "reference.json")
    traces = original["traces"]
    with safe_open(args.inputs, framework="pt", device="cuda:0") as file:
        study.equal(
            file.metadata()["reference"], ev.fingerprint(traces), "feature provenance"
        )
        real = file.get_tensor("inputs")
    if (
        real.shape != (256, 2048)
        or real.dtype != torch.bfloat16
        or not real.is_contiguous()
    ):
        raise ValueError("Expected 256 native Qwen 4 head inputs")
    result = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(check.SOURCES)]
    )
    result.update(
        build=study.experiment.check_build(ev.HERE),
        native_sha256=ev.fingerprint(traces),
        native_logits=[],
        samples={},
        peer=check.REVISION if args.peer else None,
        records=[],
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    reader = api.loader._Shards(args.root)
    w = reader.tensor("lm_head.weight", (ev.V, 2048), torch.bfloat16).cuda()
    packed = api.lossless.encode(w.view(97, 2560, 2048))
    api.lanes.transform(packed)
    if not torch.equal(bits(api.lanes.restore(packed).view_as(w)), bits(w)):
        raise RuntimeError("Lossless output weight changed")
    control = individual(real, w)
    for name, raw in zip(("short", "code"), control.split(128), strict=True):
        digest = accuracy.checksum(raw.float())
        study.equal(digest, traces[name]["raw_sha256"], "native BF16 logits")
        result["native_logits"].append(digest)
    synthetic = stress(real, control, w)
    pairs = {
        "native": (real, control),
        "rounding": (synthetic, individual(synthetic, w)),
    }
    for tag, (features, labels) in pairs.items():
        result["samples"][tag] = {
            "inputs": accuracy.checksum(features),
            "scores": accuracy.checksum(labels),
        }
    torch.cuda.synchronize()
    t = r.clock()
    index = api.winner.Index(packed)
    torch.cuda.synchronize()
    result["index_ms"] = (r.clock() - t) / 1e6
    result["index_bytes"] = index.nbytes
    if args.grouped:
        name = "model.language_model.hyper_connection_mixer.hc_norm.weight"
        gain = reader.tensor(name, (8192,), torch.bfloat16).cuda()
        torch.cuda.synchronize()
        t = r.clock()
        group_index = api.winner.Index(packed, gain=gain)
        torch.cuda.synchronize()
        result["grouped"] = {
            "index_ms": (r.clock() - t) / 1e6,
            "index_bytes": group_index.nbytes,
            "scale_sha256": accuracy.checksum(gain),
            "order_sha256": accuracy.checksum(group_index.order),
            "group": 128,
        }
    peer = load_peer(args.peer, w) if args.peer else {}
    compare = {"batched": lambda x: maximum(F.linear(x, w)), **peer}
    methods = {
        "serial": lambda x: maximum(individual(x, w)),
        **compare,
        "lossless": lambda x: maximum(api.lanes.gemv(x, packed)),
        "screen": lambda x: maximum(index.masked(x)[0]),
    }
    for d in check.WIDTHS:
        row = {"width": d}
        for tag, (data, labels) in pairs.items():
            row[tag] = verify(data, labels, d, api, packed, index, compare)
        inputs = [real[i : i + d] for i in check.STARTS]
        row["us"] = run_events(methods, inputs)
        if args.grouped:
            row["grouped"] = {
                tag: verify(data, labels, d, api, packed, group_index, {})
                for tag, (data, labels) in pairs.items()
            }
            # Cover every position. If the width does not divide 256,
            # the final window overlaps its predecessor by at most d-1.
            windows = [
                real[min(i, len(real) - d) : min(i, len(real) - d) + d]
                for i in range(0, len(real), d)
            ]
            row["windows"] = len(windows)
            row["sweep_us"] = run_events(
                {
                    "w5": methods["screen"],
                    "w4": lambda x: maximum(group_index.masked(x)[0]),
                },
                windows,
            )
        result["records"].append(row)
        print(
            "verified width",
            d,
            "retained",
            sum(row["native"]["kept"]),
            "ties",
            row["rounding"]["tied_positions"],
            flush=True,
        )
    result["verified"] = ev.fingerprint(result)
    check.validate(result, original, git=True, grouped=args.grouped)
    r.save(args.output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--peer", type=Path, help="Pinned local source of bbopen/exact-lm-head"
    )
    p.add_argument(
        "--grouped",
        action="store_true",
        help="Also check W4 and compare it with W5 on all native positions.",
    )
    p.add_argument("--records", type=Path, default=ev.OUT)
    benchmark(p.parse_args())
