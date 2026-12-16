"""Verify the GB10 wide screen on the same Qwen 4 positions and tie cases as head_bench."""

import argparse
from pathlib import Path

import kernels
import torch
from safetensors import safe_open

import accuracy
import evidence as ev
import head_bench as head
import panel_check as check
import record as r
import study
import summarize


def inspect(index, binding, x, gold, d):
    values = [[], [], []]
    kept = []
    ties = 0
    for panel, y in zip(x.split(d), gold.split(d), strict=True):
        score, bound = index.filter(panel, wide=binding)
        for tile, a, b in zip(
            panel.split(8), score.split(8), bound.split(8), strict=True
        ):
            s, t = index.filter(tile)
            ev.check(
                torch.equal(s.view(torch.int32), a.view(torch.int32))
                and torch.equal(t.view(torch.int32), b.view(torch.int32)),
                "W4 score or error bound changed a bit",
            )
        ev.check(
            bool(
                (
                    ((score - bound).bfloat16() <= y)
                    & (y <= (score + bound).bfloat16())
                ).all()
            ),
            "A native BF16 dot product lies outside the interval",
        )
        before = torch.cat([index.masked(t)[0] for t in panel.split(8)])
        after, count = index.masked(panel, wide=binding)
        ev.check(
            torch.equal(head.bits(before), head.bits(after)),
            "Changed mask or retained value",
        )
        selected = after.isfinite()
        ev.check(
            int(count) == int(selected.sum())
            and torch.equal(head.bits(after[selected]), head.bits(y[selected])),
            "Incorrect count or BF16 score",
        )
        kept.extend(selected.sum(-1).tolist())
        ties += int(((y == y.amax(-1, keepdim=True)).sum(-1) > 1).sum())
        a, b = after.float(), y.float()
        for fixed in (False, True):
            if fixed:
                a[:, list(r.EOS)] = -torch.inf
                b[:, list(r.EOS)] = -torch.inf
            ev.check(torch.equal(a.argmax(-1), b.argmax(-1)), "First maximum changed")
        for parts, t in zip(values, (score, bound, after), strict=True):
            parts.append(t)
    hashes = [accuracy.checksum(torch.cat(t)) for t in values]
    return {
        "estimates": hashes[0],
        "bounds": hashes[1],
        "shortlist": hashes[2],
        "kept": kept,
        "tied_positions": ties,
        "interval_words": 2 * gold.numel(),
        "logits_checked": gold.numel(),
        "argmax_checks": 2 * len(x),
    }


def timings(index, binding, real, d):
    # In the interval-only test the old path may leave its results split.
    # The greedy comparison includes producing a full score matrix for
    # the caller's argmax. Neither path replays a reference in the graph.
    def control(x):
        return tuple(index.filter(t) for t in x.split(8))

    return {
        "interval": head.run_events(
            {"triton": control, "rust": lambda x: index.filter(x, wide=binding)},
            real.split(d),
        ),
        "greedy": head.run_events(
            {
                "triton": lambda x: head.maximum(
                    torch.cat([index.masked(t)[0] for t in x.split(8)])
                ),
                "rust": lambda x: head.maximum(index.masked(x, wide=binding)[0]),
            },
            real.split(d),
        ),
    }


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.out / "panels.json"
    ev.check(not dest.exists(), "Choose a new panel record path")
    prior = ev.read(a.prior)
    native = ev.read(a.records / "reference.json")
    with safe_open(a.inputs, framework="pt", device="cuda:0") as src:
        ev.check(
            src.metadata()["reference"] == ev.fingerprint(native["traces"]),
            "Wrong private trace",
        )
        real = src.get_tensor("inputs")
    ev.check(
        real.shape == (256, 2048)
        and real.dtype == torch.bfloat16
        and real.is_contiguous(),
        "Unexpected activations",
    )
    data = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(check.SOURCES)]
    )
    data.update(
        prior=prior["verified"],
        build=study.experiment.check_build(ev.HERE),
        records=[],
        samples={},
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    binding = api.front.qualify(real.device)
    ev.check(binding is not None, "No GB10 binding")
    reader = api.loader._Shards(a.root)
    w = reader.tensor("lm_head.weight", (ev.V, 2048), torch.bfloat16).cuda()
    packed = api.lossless.encode(w.view(97, 2560, 2048))
    api.lanes.transform(packed)
    ev.check(
        torch.equal(head.bits(api.lanes.restore(packed).view_as(w)), head.bits(w)),
        "Output weights changed",
    )
    gain = reader.tensor(
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        (8192,),
        torch.bfloat16,
    ).cuda()
    index = api.winner.Index(packed, gain=gain)
    data["index"] = {
        "scale_sha256": accuracy.checksum(gain),
        "order_sha256": accuracy.checksum(index.order),
        "group": 128,
        "index_bytes": index.nbytes,
    }
    gold = head.individual(real, w)
    data["native_logits"] = [accuracy.checksum(t.float()) for t in gold.split(128)]
    study.equal(data["native_logits"], prior["native_logits"], "native logits")
    perturbed = head.stress(real, gold, w)
    pairs = {
        "native": (real, gold),
        "rounding": (perturbed, head.individual(perturbed, w)),
    }
    for name, (x, y) in pairs.items():
        data["samples"][name] = {
            "inputs": accuracy.checksum(x),
            "scores": accuracy.checksum(y),
        }
    study.equal(data["samples"], prior["samples"], "shared inputs")
    for d in check.WIDTHS:
        result = {"width": d, "windows": 256 // d}
        for name, (x, y) in pairs.items():
            result[name] = inspect(index, binding, x, y, d)
        result.update(timings(index, binding, real, d))
        data["records"].append(result)
    data["verified"] = ev.fingerprint(data)
    for row in check.validate(data, native, prior, git=True):
        print(row, flush=True)
    r.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "inputs", "out"):
        p.add_argument(path, type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--prior", type=Path, default=check.head.DST / "grouped.json")
    run(p.parse_args())
