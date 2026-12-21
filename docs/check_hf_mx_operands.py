"""Collect 12 matched expert operands from an unmodified Qwen 4 BF16 run.

The public record contains counts and SHA-256 hashes. Save the small
local replay buffers separately and keep them out of the repository.
"""

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_qsa_activity as activity
from check_hf_qsa_activity import check, cold, ev, pf

OUT = activity.OUT.with_name("hf-mx-operands")
DRIVERS = (*activity.DRIVERS, Path(__file__).resolve())
LAYERS = (0, 15, 39)
INDEX = 3
NAMES = ("tokens", "up", "hidden", "down")


def select(counts, n):
    check(
        len(counts) == 256
        and all(type(x) is int and 0 <= x <= n for x in counts)
        and sum(counts) == n * 8,
        "Invalid routing counts",
    )
    expert = counts.index(max(counts))
    return expert, min(1024, 128 * (counts[expert] // 128))


def sha(tensor):
    import torch

    return hashlib.sha256(
        tensor.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def capture(layer, x, labels, projections, destination):
    import torch
    from safetensors.torch import save_file

    n = len(x)
    check(
        labels.shape == (n, 8)
        and labels.dtype == torch.int64
        and x.shape == (n, 2048)
        and len(projections) == 2,
        "Wrong route shapes",
    )
    labels = labels.flatten()
    counts = labels.cpu().bincount(minlength=256).tolist()
    expert, m = select(counts, n)
    index, hidden = projections[0]
    order, out = projections[1]
    check(
        torch.equal(index, order)
        and index.dtype == torch.int64
        and index.shape == (n * 8,),
        "Unexpected permutation",
    )
    check(
        torch.equal(index.sort().values, torch.arange(n * 8, device=index.device)),
        "Incorrect sorted index",
    )
    check(torch.equal(labels[index], labels.sort().values), "Wrong expert sort")
    # Recover original token order, independently of the order of tied labels.
    slots = (labels == expert).nonzero().flatten()
    tokens = slots // 8
    check(tokens.unique().numel() == counts[expert], "Repeated route")
    seq = index.argsort()[slots[:m]]
    data = {
        "tokens": tokens[:m],
        "up": x[tokens[:m]],
        "hidden": hidden[seq],
        "down": out[seq],
    }
    for key, k in (("up", 2048), ("hidden", 512), ("down", 2048)):
        t = data[key]
        check(
            t.shape == (m, k)
            and t.dtype == torch.bfloat16
            and torch.isfinite(t).all().item(),
            "Unexpected expert vectors",
        )
    data = {key: t.detach().contiguous().cpu() for key, t in data.items()}
    path = destination / f"{n}-{layer}.safetensors"
    check(not path.exists(), "Overwriting a sample")
    save_file(data, path)
    return {
        "layer": layer,
        "expert": expert,
        "rows": m,
        "counts": counts,
        "hashes": {name: sha(t) for name, t in data.items()},
    }


def observe(runner, tok, buf, d, raw, ref, targets, *, unit, destination):
    from importlib import import_module
    from unittest.mock import patch

    package = type(runner).__module__.rsplit(".", 1)[0]
    op = import_module(package + ".exponent_stage")
    routed, project = op.routed, op._project
    d["operands"] = {k: [] for k in activity.KEYS}
    names = {n: k for k, n in activity.KEYS.items()}
    visited = {n: 0 for n in names}

    def intercept(binding, x, ids, *args):
        n = len(x)
        layer = visited[n]
        visited[n] += 1
        if layer not in LAYERS:
            return routed(binding, x, ids, *args)
        saves = []

        def log(binding, x, w, index, plan, silu):
            check(
                w.suffix == ("up" if not saves else "down"),
                "Unexpected projection order",
            )
            y = project(binding, x, w, index, plan, silu)
            saves.append((index, y))
            return y

        with patch.object(op, "_project", log):
            result = routed(binding, x, ids, *args)
        rec = capture(layer, x, ids, saves, destination)
        d["operands"][names[n]].append(rec)
        print(n, layer, rec["expert"], rec["rows"], file=sys.stderr, flush=True)
        return result

    with patch.object(op, "routed", intercept):
        activity.observe(
            runner, tok, buf, d, raw, ref, targets, unit=unit, destination=None
        )
    check(set(visited.values()) == {40}, "Missing expert layers")


def inspect(samples):
    check(set(samples) == set(activity.KEYS), "Missing prompts")
    total = 0
    for k, n in activity.KEYS.items():
        for layer, row in zip(LAYERS, samples[k], strict=True):
            expert, m = select(row["counts"], n)
            check(
                set(row) == {"layer", "expert", "rows", "counts", "hashes"}
                and type(row["layer"])
                is type(row["expert"])
                is type(row["rows"])
                is int
                and (row["layer"], row["expert"], row["rows"]) == (layer, expert, m)
                and set(row["hashes"]) == set(NAMES),
                "Wrong projection or expert",
            )
            for digest in row["hashes"].values():
                ev.sha(digest)
            total += m
    return total


def audit(d, inputs, i, git):
    check(i == INDEX and d["arm"] == "staged", "Use the lossless model")
    prior = ev.read(inputs / "hf-qsa-activity" / pf.filename(i))
    activity.audit(prior, inputs, i, git)
    anchor = ev.read(inputs / "hf-prefill" / pf.filename(i))
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=cold.OPTIONS,
        sources=activity.SOURCES,
        cli_reference=anchor["prompt"],
    )
    for name in ("tokenizer", "prompt", "events", "launches", "activity"):
        check(d[name] == prior[name], "Changed attention, routes or first-token state")
    check(
        [r["tokens"] for r in d["probes"]] == list(activity.KEYS.values())
        and all(cold.positive(r["ns"]) for r in d["probes"]),
        "Missing setup",
    )
    return common, inspect(d["operands"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", choices=(INDEX,), type=int)
    for k in ("root", "fixtures", "repo", "local-replay"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.measure is not None:
        check(
            a.root and a.fixtures and a.repo and a.git and a.local_replay,
            "Missing inputs",
        )
        unit = cold.from_repo(a.repo)
        check(
            cold.public.digest(
                (a.root / "tokenizer-compat/tokenizer.json").read_bytes()
            )
            == cold.VOCAB,
            "Different tokenizer",
        )
        private = a.local_replay.resolve()
        check(
            not private.is_relative_to(pf.HERE.parent)
            and not private.is_relative_to(a.folder.resolve()),
            "Choose a separate private directory",
        )
        private.mkdir(mode=0o700, parents=True, exist_ok=False)
        a.cached = None
        pf.measure(
            a,
            probe=partial(observe, unit=unit, destination=private),
            validate=audit,
            drivers=DRIVERS,
            options=cold.OPTIONS,
            sources=activity.SOURCES,
        )
        return
    record = ev.read(a.folder / pf.filename(INDEX))
    _, total = audit(record, a.inputs, INDEX, a.git)
    print(json.dumps({"rows": total, "operands": ev.fingerprint(record["operands"])}))


if __name__ == "__main__":
    main()
