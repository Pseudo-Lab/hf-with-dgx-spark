"""Score public next-token positions against the Basalt Qwen4 BF16 distribution."""

import numpy as np


def grouped(ref, which, at, actual, top, top_lp, floor):
    """K retained reference IDs and one aggregate tail per scored position.

    actual contains the *uncensored* model log-probabilities of all retained
    IDs. For comparability with the public scorer compute a second view with
    its top-256 floor, except for each known target. Top-1 uses lowest ID on
    ties. No row without the target in the reference enters either NLL sum.
    """
    start = ref["row_off"][which]
    n = len(which)
    ix = np.arange(int(start[0]), int(start[0]) + len(at))
    base = start - start[0]
    ids = ref["topk_ids"][ix]
    lp = ref["topk_lp"][ix].astype(np.float64)
    p = np.exp(lp)
    tail = ref["leftover"][which].astype(np.float64)
    gold = ids[base]
    matches = ids == ref["tokens"][which[at] + 1]
    bad = actual < floor[at]
    bound = np.where(matches, actual, np.maximum(actual, floor[at]))

    def divergence(vals):
        q = vals.astype(np.float64)
        terms = np.add.reduceat(p * (lp - q), base)
        outside = (1.0 - np.add.reduceat(np.exp(q), base)).astype(np.float32)
        nonzero = tail > 0
        denom = np.maximum(outside[nonzero].astype(np.float64), 1.0e-12)
        terms[nonzero] += tail[nonzero] * np.log(tail[nonzero] / denom)
        if len(terms) != n or not np.isfinite(terms).all():
            raise ValueError("Nonfinite or incomplete grouping")
        return float(terms.sum())

    return {
        "top1": int(np.sum(gold == top)),
        "top1_with_ties": int(np.sum(actual[base] == top_lp)),
        "below_floor": int(np.sum(bad)),
        "target_recovered": int(np.sum(matches & bad)),
        "kl_sum": divergence(bound),
        "direct_kl_sum": divergence(actual),
        "nll": float(-actual[matches].astype(np.float64).sum()),
    }


def score(logits, ref, entry):
    import torch

    meta, lo, which, at = entry
    device = logits.device

    def transfer(values):
        return torch.as_tensor(values, device=device, dtype=torch.long)

    indices = transfer(which - lo)
    offset = ref["row_off"][which[0]]
    ids = transfer(ref["topk_ids"][offset : offset + len(at)])
    positions = transfer(at)
    gathered = []
    top = []
    peak = []
    floor = []
    cursor = 0
    # Limit FP32 scratch to 192 vocabulary rows. Avoid keeping per-position
    # model logits on host, including in published records.
    for rows in indices.split(192):
        n = len(rows)
        end = cursor + n
        begin, stop = np.searchsorted(at, [cursor, end])
        lp = torch.nn.functional.log_softmax(
            logits.index_select(0, rows), dim=-1, dtype=torch.float32
        )
        mx, choice = lp.max(dim=1)
        top.append(choice)
        peak.append(mx)
        floor.append(lp.topk(256, dim=1, sorted=False).values.amin(dim=1))
        gathered.append(lp[positions[begin:stop] - cursor, ids[begin:stop]])
        cursor = end
        del lp

    def host(seq):
        return torch.cat(seq).cpu().numpy()

    if cursor != meta["answers"] or sum(map(len, gathered)) != meta["entries"]:
        raise ValueError("Missing reference log-probabilities")
    return grouped(ref, which, at, host(gathered), host(top), host(peak), host(floor))
