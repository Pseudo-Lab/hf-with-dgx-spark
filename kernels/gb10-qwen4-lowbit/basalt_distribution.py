"""Full local next-token distributions on the pinned Basalt assistant rows."""

import hashlib
import shutil

import torch

import evidence as ev

BLOCK = 64
FLOOR = 46 << 30


def write(path, tensor, *, floor=FLOOR):
    """Store only the current fold's exact, local BF16 assistant logits."""
    ev.check(
        tensor.ndim == 2
        and tensor.dtype == torch.bfloat16
        and shutil.disk_usage(path.parent).free >= floor + tensor.numel() * 2,
        "Insufficient disk headroom or invalid reference",
    )
    raw = memoryview(tensor.contiguous().cpu().view(torch.uint8).numpy()).cast("B")
    with path.open("xb") as f:
        ev.check(f.write(raw) == len(raw), "Short reference write")
    return hashlib.sha256(raw).hexdigest()


def read(path, shape, digest):
    ev.check(
        len(shape) == 2 and path.stat().st_size == shape[0] * shape[1] * 2,
        "Wrong reference size",
    )
    tensor = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
    raw = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
    with path.open("rb") as f:
        ev.check(
            f.readinto(raw) == len(raw)
            and not f.read(1)
            and hashlib.sha256(raw).hexdigest() == digest,
            "Changed reference",
        )
    return tensor


def compare(left, right, targets, public, block=BLOCK):
    """left and right are original BF16 logits, not public top-k approximations."""
    n, v = left.shape
    ev.check(
        left.shape == right.shape
        and left.dtype == right.dtype == torch.bfloat16
        and targets.shape == public.shape == (n,)
        and v >= 2
        and n > 0
        and block > 0,
        "Wrong comparison shape",
    )
    counts = []
    sums = []
    # All reductions over the full vocabulary use FP64. Count tie-inclusive
    # matches in both directions, in addition to the lowest-ID rule.
    for start in range(0, n, block):
        span = slice(start, start + block)
        a = left[span].to(device=right.device)
        b = right[span]
        gold = targets[span]
        peer = public[span]
        changed = (a.view(torch.int16) != b.view(torch.int16)).sum(dim=1)
        la = a.log_softmax(1, dtype=torch.float64)
        lb = b.log_softmax(1, dtype=torch.float64)
        pa = la.exp()
        pb = lb.exp()
        # Rank the original scores. Even FP64 log_softmax can collapse
        # distinct small BF16 values when subtracting the log normalizer.
        va, ia = a.max(dim=1)
        vb, ib = b.max(dim=1)
        margin = a.topk(2, dim=1).values.double()
        gap = margin[:, 0] - margin[:, 1]
        same = ia == ib
        hit_a = ia == gold
        hit_b = ib == gold
        out = {
            "different_logits": changed.sum(),
            "different_rows": (changed > 0).sum(),
            "top1": same.sum(),
            "both_public": (same & (ia == peer)).sum(),
            "base_public": (~same & (ia == peer)).sum(),
            "candidate_public": (~same & (ib == peer)).sum(),
            "neither_equal": (same & (ia != peer)).sum(),
            "neither_different": (~same & (ia != peer) & (ib != peer)).sum(),
            "base_wins": (hit_a & ~hit_b).sum(),
            "candidate_wins": (~hit_a & hit_b).sum(),
            "both_correct": (hit_a & hit_b).sum(),
            "base_in_candidate_ties": (b.gather(1, ia[:, None]).flatten() == vb).sum(),
            "candidate_in_base_ties": (a.gather(1, ib[:, None]).flatten() == va).sum(),
        }
        for label, mask in (
            ("tie", gap == 0),
            ("narrow", (gap > 0) & (gap <= 1)),
            ("medium", (gap > 1) & (gap <= 4)),
            ("wide", gap > 4),
        ):
            out[label] = mask.sum()
            out[label + "_changed"] = (mask & ~same).sum()
        measures = {
            "kl": (pa * (la - lb)).sum(),
            "reverse_kl": (pb * (lb - la)).sum(),
            "tv": (pa - pb).abs().sum() * 0.5,
            "base_nll": -la.gather(1, gold[:, None]).sum(),
            "candidate_nll": -lb.gather(1, gold[:, None]).sum(),
        }
        counts.append(torch.stack(list(out.values())))
        sums.append(torch.stack(list(measures.values())))
        del a, b, changed, pa, pb, la, lb
    return dict(zip(out, torch.stack(counts).sum(dim=0).tolist(), strict=True)) | dict(
        zip(measures, torch.stack(sums).sum(dim=0).tolist(), strict=True)
    )
