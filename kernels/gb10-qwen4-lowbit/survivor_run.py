"""Time one full frozen Qwen4 conversion, then paired layers and PLE shards."""

import argparse
import gc
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

import accuracy
import dash_run
import evidence as ev
import expert_cache_check as cache
import expert_model_run as model
import micro_check
import record as r
import retrieval_check
import search_check
import study
import survivor_check as check
import table_fit_check as tables


def stamp(module):
    # Include signed zeros, scales and every word. No float conversions.
    return ev.fingerprint(
        {k: accuracy.checksum(v) for k, v in module.state_dict().items()}
    )


def search(api, tag):
    return api.rust_viterbi(tag == "B")


def experiment(api, sample, x, prior, *, context=search, warm="AB", order=check.ORDER):
    mode, bits, _, _, n = sample
    ev.check(x.numel() == n, "Wrong number of weights")
    table = mode == "ple"
    source = ev.fingerprint([accuracy.checksum(t) for t in (x, prior) if t is not None])

    def convert():
        if table:
            result = api.trellis.Table(len(x), bits, x.device)
            result.fill(x, 0, signed_scales=True)
            return result
        return api.trellis.pack(
            x,
            bits,
            128,
            prior,
            signed_scales=True,
            cyclic=mode == "cyc",
            closed_search=mode == "cyc",
        )

    measured = []
    reference = None
    for tag in warm + order:
        with context(api, tag) as counts:
            start = r.clock()
            out = convert()
            ns = r.clock() - start
        digest = stamp(out)
        if reference is None:
            reference = digest
        ev.check(digest == reference, "Different packed bits")
        measured.append({"arm": tag, "calls": dict(counts), "ns": ns, "result": digest})
        del out
    print("sample", *sample, flush=True)
    return {
        "sample": list(sample),
        "source": source,
        "result": reference,
        "times": measured[len(warm) :],
    }


def samples(api, root, *, protocol=check, trial=experiment):
    rows = []
    reader = api.loader._Shards(root)
    cases = list(protocol.experiments())
    for i in protocol.LAYERS:
        prefix = f"{api.loader.PREFIX}{i}."
        gain = (
            reader.tensor(
                prefix + "mlp_hyper_connection.hc_norm.weight", (8192,), torch.bfloat16
            )
            .clone()
            .cuda()
        )
        for j, part in enumerate(("up", "down")):
            name = ("gate_up_proj", "down_proj")[j]
            shape = micro_check.SHAPES[2 * i + j]
            x = (
                reader.tensor(prefix + "mlp.experts." + name, shape, torch.bfloat16)[:8]
                .clone()
                .cuda()
            )
            if j == 0:
                priors = api.h16_priors(x, gain)
            for sample in cases:
                if sample[2:4] == (i, part):
                    rows.append(trial(api, sample, x, priors[j]))
    for shard, index in protocol.SHARDS:
        name = f"{api.loader.NGRAM}.shard_{shard}.weight"
        start = index * tables.CHUNK
        src = reader.tensor(name, (tables.BLOCK, 128), torch.bfloat16)
        x = src[start : start + tables.CHUNK].clone().cuda()
        for sample in cases:
            if sample[2:4] == (shard, index):
                rows.append(trial(api, sample, x, None))
    protocol.paired(rows)
    return rows


def compare(model, path, api, mask):
    # File mappings stay on the CPU. Copy the candidate to ordinary CPU
    # memory in 16 MiB slabs before comparing it with the reference file.
    data = model.state_dict()
    total = 0
    with safe_open(path, framework="pt", device="cpu") as f:
        ev.check(
            f.metadata() == api.expert_store.metadata(mask)
            and set(f.keys()) == set(data),
            "Different layout",
        )
        for k, v in data.items():
            orig = f.get_tensor(k)
            ev.check(
                orig.shape == v.shape
                and orig.dtype == v.dtype
                and v.is_contiguous()
                and orig.is_contiguous(),
                "Different tensor shape or dtype",
            )
            for a, b in zip(
                accuracy.bits(v).split(2**24),
                accuracy.bits(orig).split(2**24),
                strict=True,
            ):
                ev.check(torch.equal(a.cpu(), b), "Packed mismatch at " + k)
                total += a.numel()
    return total


def complete(a, packages, refs, target, ref, d, *, panel_calls=None):
    api, rust, att, rms = packages
    mask = refs["plans"]["plans"][check.PROFILE]["mask"]
    path = a.private / "expert-cache" / (check.PROFILE + ".safetensors")
    ev.check(path.stat().st_size == ref["file_bytes"], "Wrong reference file size")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    torch.cuda.reset_peak_memory_stats()
    with api.rust_viterbi() as counts:
        start = r.clock()
        m = api.load_expert_widths(a.root, mask)
        d["load_ns"] = r.clock() - start
    d["calls"] = dict(counts)
    if panel_calls is not None:
        d["panel_load"] = dict(panel_calls)
    d["layers"] = len(m.model.language_model.layers)
    d["peak"] = torch.cuda.max_memory_allocated()
    print("loaded", d["load_ns"] / 1e9, d["calls"], flush=True)
    d["cache"] = study.file_hash(path)
    study.equal(d["cache"], ref["cache"], "Trusted portable reference")
    d["compared_bytes"] = compare(m, path, api, mask)
    ev.check(
        d["compared_bytes"] == ref["portable_bytes"], "Incomplete tensor comparison"
    )
    print("checked", d["compared_bytes"], flush=True)
    api.prepare_(m)
    if panel_calls is not None:
        d["panel_prepare"] = dict(panel_calls)
    d["restored"] = model.decoded(api, m)
    study.equal(d["restored"], ref["restored"], "Restored model")
    d["config"] = cache.public.config("B")
    d["settings"] = cache.public.common.settings(cache.CONFIG, "rust")
    draft = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        **d["config"],
    )
    with api.decoder(
        m,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        draft=draft,
        retain_prefill=True,
        **d["settings"],
    ) as runner:
        d["traces"] = r.runner_stamp(runner, tok)
        study.equal(d["traces"], target["traces"], "IDs, scores, logits and caches")
    d["after"] = model.decoded(api, m)
    print("whole-model traces verified", flush=True)


@torch.inference_mode()
def run(a):
    dst = a.folder / "result.json"
    partial = a.folder / "full.json"
    a.folder.mkdir(parents=True, exist_ok=True)
    ev.check(not dst.exists(), "Use a fresh output directory")
    r.setup()
    refs = cache.model.references(a.inputs, True)
    target = cache.target(refs, a.inputs / "expert-widths", check.PROFILE, True)
    ref = ev.read(a.inputs / "expert-cache" / check.PROFILE / "direct.json")
    cache.verify(
        ref, refs, check.PROFILE, "direct", target, cache.stock(a.inputs), True
    )
    packages = dash_run.modules()
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        profile=check.PROFILE,
        mask=ref["mask"],
        control=ref["verified"],
        threads=packages[0].survivor.THREADS,
        order=check.ORDER,
    )
    if partial.exists():
        loaded = ev.read(partial)
        ev.check(
            loaded.pop("verified") == ev.fingerprint(loaded)
            and all(loaded[k] == v for k, v in d.items()),
            "Changed partial experiment",
        )
        d = loaded
    else:
        complete(a, packages, refs, target, ref, d)
        r.save(partial, {**d, "verified": ev.fingerprint(d)})
    gc.collect()
    torch.cuda.empty_cache()
    d["samples"] = samples(packages[0], a.root)
    d["verified"] = ev.fingerprint(d)
    check.compare(d, a.inputs, True)
    r.save(dst, d)
    print("verified", d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
