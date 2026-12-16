"""Verify the order of ranked Qwen4 index scores on GB10 before top-k."""

import argparse
from itertools import combinations
from pathlib import Path

import torch

import accuracy
import evidence as ev
import index_order_check as check
import record as r
import study
import summarize


def prior(q, keys):
    x = q.float().view(-1, 4, 128)
    mat = keys.float().view(-1, 128).T

    def part(t):
        return (t.view(-1, 128) @ mat).view(-1, 4, keys.size(1))

    if len(x) <= 4:
        return part(x)
    return torch.cat([part(a) for a in x.split(4)])


def original(q, keys):
    """Match single-token Qwen4MoeIndexer, including its tensor ranks."""
    return torch.matmul(q.float(), keys.transpose(-1, -2).float().unsqueeze(1))


def cases():
    triples = torch.tensor(
        list(combinations(range(128), 3)), device="cuda", dtype=torch.long
    )
    n = len(triples) * 3
    rows = torch.arange(n, device="cuda")
    idx = triples[
        (rows // 3)[:, None], (rows[:, None] + torch.arange(3, device="cuda")) % 3
    ]
    x = torch.zeros((n + 8192, 128), device="cuda", dtype=torch.bfloat16)
    vals = x.new_tensor([1.0, 2.0**35, -(2.0**35)])
    x[:n].scatter_(1, idx, vals.expand(n, 3))
    return x


def tree(x, n, d, fn):
    q = x.new_ones((d, 1, 4, 128))
    count = check.TRIPLES * 3
    outputs = []
    for start in range(0, count, n):
        keys = x[start : start + n].view(1, n, 128)
        actual = fn(q, keys).reshape(d * 4, n)
        outputs.append(actual)
    y = torch.cat(outputs, dim=1)[:, :count]
    ev.check(torch.equal(y, y[0:1].expand_as(y)), "Row-dependent sum")
    v = y[0].view(-1, 3)
    ev.check(
        bool((((v == 0) | (v == 1)).all()) & (v.sum(1) == 1).all()),
        "Wrong cancellation",
    )
    return accuracy.checksum(v.argmax(-1).byte())


def bits(t):
    return t.contiguous().view(torch.int32)


def compare(fn, n):
    q = torch.randn((16, 1, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, n, 128), device="cuda", dtype=q.dtype)
    oracle = torch.cat([original(x[None], k) for x in q]).reshape(16, 4, n)
    results = []
    for d in check.WIDTHS:
        a = prior(q[:d], k)
        b = fn(q[:d], k)
        ref = oracle[:d]
        results.append(
            {
                "d": d,
                "old": int((bits(a) != bits(ref)).sum()),
                "new": int((bits(b) != bits(ref)).sum()),
                "fp32": ref.numel(),
                "reference": accuracy.checksum(ref),
                "actual": accuracy.checksum(b),
            }
        )
    return results


def unpadded(fn):
    q = torch.randn((16, 1, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 8192, 128), device="cuda", dtype=q.dtype)
    entries = []
    for w in check.GROUPS:
        scores = fn(q, k[:, :w])
        mismatches = []
        for size in range(w // 2 + 1, w + 1):
            i = size % 16
            native = original(q[i : i + 1], k[:, :size]).reshape(4, size)
            mismatches.append((bits(scores[i, :, :size]) != bits(native)).sum())
        values = torch.stack(mismatches).tolist()
        entries.append(
            {
                "width": w,
                "lengths": len(values),
                "fp32": 4 * sum(range(w // 2 + 1, w + 1)),
                "mismatches": sum(values),
                "incorrect_lengths": sum(n > 0 for n in values),
            }
        )
    return entries


def example(api):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        select_compression_indices,
    )

    q = torch.zeros((4, 1, 4, 128), device="cuda", dtype=torch.bfloat16)
    q[:, :, 0, [0, 1, 16]] = 1
    k = q.new_zeros((1, 8192, 128))
    k[:, :511, 0] = 1
    k[:, 511, 0] = 2.0**-26
    k[:, 512, [0, 1, 16]] = k.new_tensor([1.0, 2.0**-25, -1.0])
    pos = torch.arange(2051, 2055, device=q.device)
    # The attention distribution is uniform over visible keys.
    # Only group 512 has a nonzero V, so membership affects all heads.
    keys = q.new_zeros((1, 2, 32768, 256))
    val = torch.zeros_like(keys)
    val[:, :, 2048:2052] = 1.0
    a = q.new_zeros((4, 1, 16, 256))
    masks = []
    references = []
    for i in range(4):
        n = 2052 + i
        dot = original(q[i : i + 1], k[:, : (n + 3) // 4])
        score = dot.relu().sum(-2) / 128**0.5
        counts = torch.arange(n + 1, device=q.device)[None]
        ids = select_compression_indices(score, counts, 2048, 4)
        mask = api.qsa._selection_mask(ids, n).view(1, 1, 1, n)
        out = torch.nn.functional.scaled_dot_product_attention(
            a[i].view(1, 2, 8, 256),
            keys[:, :, :n].contiguous(),
            val[:, :, :n].contiguous(),
            mask,
            scale=0.0625,
        )
        masks.append(mask.flatten())
        references.append(out.reshape_as(a[i]))
    ref = torch.stack(references)
    outputs = {"native": accuracy.checksum(ref)}
    unsafe = torch.zeros((32768,), device=q.device, dtype=torch.bool)
    for name, fn in (("prior", prior), ("fixed", api.ranking.scores)):
        dot = fn(q, k)
        # Invoke the device selector in both cases. The default code
        # also re-runs this selection in the independent assertion below.
        mask = api.membership.decode(dot, pos)
        ev.check(mask is not None, "Missing CUDA Rust selector")
        if name == "fixed":
            ev.check(
                torch.equal(mask, api.causal.selection(q, k, pos)),
                "Different selection path",
            )
        out = api.causal.attend(a, keys, val, pos, mask, unsafe=unsafe)
        outputs[name] = {
            "dot": dot[:, 0, 512].tolist(),
            "values": out[:, 0, 0, 0].tolist(),
            "mask_errors": sum(
                int((mask[j, : len(v)] != v).sum()) for j, v in enumerate(masks)
            ),
            "bf16_errors": int((out.view(torch.int16) != ref.view(torch.int16)).sum()),
            "digest": accuracy.checksum(out),
        }
    return outputs


@torch.inference_mode()
def run(args):
    r.setup()
    ev.check(torch.get_float32_matmul_precision() == "highest", "Use FP32")
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    data.update(
        build={
            p.name: study.experiment.check_build(p) for p in (ev.HERE, summarize.ATTN)
        },
        trees=[],
        random=[],
    )
    api = study.experiment.kernel()
    fn = api.ranking.scores
    x = cases()
    for n in check.GROUPS:
        for d in range(1, 5):
            data["trees"].append(
                {
                    "capacity": n * 4,
                    "queries": d,
                    "prior": tree(x, n, d, prior),
                    "fixed": tree(x, n, d, fn),
                }
            )
        data["random"].append({"width": n, "rows": compare(fn, n)})
        print("checked", n, flush=True)
    del x
    data["lengths"] = unpadded(fn)
    data["example"] = example(api)
    print(data["example"], flush=True)
    data["verified"] = ev.fingerprint(data)
    check.verify(data, ev.read(args.records / "reference.json"), git=True)
    r.save(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError("Use a fresh output file")
    run(args)
