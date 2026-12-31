"""Verify expert-specific W3/P4 codes against independently reconstructed Qwen4 models."""

import argparse
import importlib
from pathlib import Path

import torch
from safetensors import safe_open

import accuracy
import dash_run as dash
import evidence as ev
import expert_model_check as check
import grading
import h16_run
import holdout
import many_run
import packed_queue_run as queue
import record as r
import retrieval_check
import search_check
import study
import wiki_trace


def source(a):
    return [a.private / (k + ".safetensors") for k in check.INPUTS]


def independent(a, api, refs, d, layout):
    """Choose from two full matrices. No selected banks or signed lookups here.

    native: eager PyTorch decompression, then the Transformers MoE.
    oracle: known CUDA readers, then the verified lossless BF16 exponent
    layout, retaining the exact same weights in a second representation.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    paths = source(a)
    for path, h in zip(paths, refs["hashes"], strict=True):
        study.equal(study.file_hash(path), h, "Source checkpoint")
    model = api.load_cache(a.root, paths[0])
    native = a.mode == "native"
    dev = torch.device("cuda", torch.cuda.current_device())
    if native:
        api.interleave_(model)
        d["source_rows"] = []
    else:
        api.prepare_(model, rust_w3=True)
        exp = importlib.import_module(api.__name__ + ".exponent")
        binding = exp.qualify(dev)
    slab = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    restored = []
    widths = check.widths.choices(layout["mask"])
    with safe_open(paths[1], framework="pt", device="cpu") as table:
        for i, layer in enumerate(model.model.language_model.layers):
            prev = layer.mlp.experts
            if native:
                with torch.device("meta"):
                    dst = Qwen4MoeTextExperts(prev.config)
            parts = []
            decoded = [[], []]
            for j, (key, target) in enumerate(
                (("up", "gate_up_proj"), ("down", "down_proj"))
            ):
                left = getattr(prev, key)
                right = api.microscale.Expert(left.shape, dev)
                right.low.copy_(
                    table.get_tensor(
                        f"{api.loader.PREFIX}{i}.mlp.experts.{key}.low"
                    ).clone()
                )
                if native:
                    three, four = left.reference(), right.reference()
                else:
                    right.fragment_words = True
                    three = api.kernels.mixed.w3.audit_weights(left)
                    four = api.microscale.audit_weights(right)
                decoded[0].append(wiki_trace.digest(three, slab))
                decoded[1].append(wiki_trace.digest(four, slab))
                take = torch.tensor(widths[i * 2 + j], device=dev).view(256, 1, 1) == 4
                raw = torch.where(take, four, three)
                del three, four, right
                restored.append(wiki_trace.digest(raw, slab))
                if native:
                    setattr(dst, target, torch.nn.Parameter(raw, requires_grad=False))
                else:
                    parts.append(exp.Exponents(raw, binding))
                del raw
            study.equal(
                decoded, refs["weights"]["rows"][i]["decoded"], "Source operands"
            )
            if native:
                d["source_rows"].append(decoded)
                layer.mlp.experts = dst.eval()
                api.model._validate(dst)
            else:
                layer.mlp.experts = api.model.PackedExperts(prev, *parts)
            del prev, left
            if (i + 1) % 10 == 0:
                torch.cuda.empty_cache()
                print("reconstructed", i + 1, flush=True)
    if native:
        d["expert_bytes"] = sum(
            w.nbytes
            for layer in model.model.language_model.layers
            for w in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj)
        )
        d["restored"] = restored
    else:
        d["assembled"] = restored
    return model.eval()


def corpus(model, tok, private, d, expected=None):
    """All BF16 logits, including the final position of every 2048-token block."""
    blocks = []
    slab = torch.empty(32 * 2**20, dtype=torch.uint8, device="cpu")

    def call(**options):
        result = model(**options)
        ids = options["input_ids"]
        logits = result.logits
        ev.check(
            ids.size(0) == 1
            and logits.shape == (*ids.shape, ev.V)
            and logits.dtype == torch.bfloat16,
            "Different WikiText shape",
        )
        row = {
            "block": len(blocks),
            "tokens": ids.numel(),
            "input_sha256": accuracy.checksum(ids),
            "bf16_sha256": wiki_trace.digest(logits, slab),
        }
        if expected is not None:
            study.equal(row, expected["full_wiki"][len(blocks)], "WikiText raw logits")
        blocks.append(row)
        return result

    torch.cuda.empty_cache()
    d["wiki"] = accuracy.wikitext(call, tok, private / "wiki")
    d["full_wiki"] = blocks
    if expected is not None:
        study.equal(d["wiki"], expected["wiki"], "WikiText scores")
    print("WikiText", check.wiki(d), flush=True)


def grade(case, tok, ids, x, logits, slab):
    task, subject, idx, _, gold = case
    raw = torch.cat(logits).view(len(ids), ev.V).float()
    ev.check(
        torch.isfinite(raw).all() and raw.argmax(-1).tolist() == ids,
        "Invalid greedy output",
    )
    row = {
        "task": task,
        "subject": subject,
        "row": idx,
        "ids_sha256": accuracy.digest(x[0].tolist()),
        "length": len(ids),
        "eos": ids[-1] in accuracy.EOS,
        "output_sha256": accuracy.digest(ids),
        "logits_sha256": wiki_trace.digest(raw, slab),
    }
    text = tok.decode(ids, skip_special_tokens=True)
    if task == "kmmlu":
        first = r.q.grade_choices(
            raw[0, 32:36].tolist(), ids[0], [32, 33, 34, 35], gold
        )
        option = grading.leading(text)
        row.update(
            correct=option == gold,
            first=first["correct"],
            choice=first["choice_correct"],
            option_logits=first["scores"],
            letter=option,
        )
    else:
        row.update(holdout.arithmetic(text, gold, row["eos"]))
    return row


def answers(a, worker, tok, work, d):
    """Take each private cache exactly at the natural stop, before slot reuse."""
    d.update(moves={}, results=[], cache=[])
    slab = torch.empty(16 * 2**20, dtype=torch.uint8, device="cpu")
    cases = list(holdout.questions(r.q))
    histories = []
    for name, (_, _, limit) in check.queue.fifo.SPLITS.items():
        indices = check.queue.fifo.inputs(name, 0)
        prompts = [work[i].input_ids for i in indices]
        snapshots = [None] * len(prompts)

        def finish(j, slot, prompts=prompts, snapshots=snapshots):
            n = slot.length
            ev.check(
                snapshots[j] is None and n == int(slot.position.item()),
                "Different final counter",
            )
            snapshots[j] = {
                "prompt": prompts[j].size(1),
                "n": n,
                "state": r.cache_stamp(r.from_runner(slot, n), n),
            }

        ids, scores = worker.generate_queue(
            prompts, limit, output_logits=True, inspect_final=finish
        )
        d["moves"][name] = worker.transitions
        for i, x, out, values, c in zip(
            indices, prompts, ids, scores, snapshots, strict=True
        ):
            ev.check(
                c["n"] == x.size(1) + len(out) - 1 and i == len(histories),
                "Bad EOS or request order",
            )
            d["results"].append(grade(cases[i], tok, out, x, values, slab))
            d["cache"].append(c)
            histories.append(out)
        del scores, values
        print(
            "graded",
            name,
            len(histories),
            sum(x["correct"] for x in d["results"]),
            flush=True,
        )
    if a.mode == "selected":
        path = a.private / "holdout" / (a.profile + ".json")
        if path.exists():
            study.equal(
                ev.read(path), histories, "Previously generated private answers"
            )
        else:
            r.save(path, histories)


def decoded(api, model):
    def restore(w):
        if type(w) is api.trellis.Expert:
            return api.kernels.mixed.w3.audit_weights(w)
        if type(w) is api.microscale.Expert:
            return api.microscale.audit_weights(w)
        return w.restore()

    return h16_run.matrix_digests(h16_run.matrices(model), restore)


def run_queue(a, d, api, att, rms, model, layout, tok, work, control, other):
    d.update(native=control["verified"], inputs=holdout.INPUT_SHA, capacity=2048)
    d["matrices"] = [w.nbytes for w in h16_run.matrices(model)]
    d["expert_bytes"] = sum(d["matrices"])
    d["target_bytes"] = sum(t.nbytes for t in model.state_dict().values())
    dev = torch.device("cuda", torch.cuda.current_device())
    d["tables"] = (
        sum(t.nbytes for t in api.microscale.tables(dev)) if a.mode == "selected" else 0
    )
    ev.check(
        d["target_bytes"] == check.widths.FIXED + d["expert_bytes"],
        "Wrong non-expert byte count",
    )
    if a.mode == "selected":
        study.equal(d["matrices"], layout["stats"]["matrix_bytes"], "Live bytes")
    else:
        study.equal(d["assembled"], control["restored"], "Independent full matrices")
    d["before"] = decoded(api, model)
    study.equal(d["before"], control["restored"], "All 32B selected BF16 words")
    torch.cuda.empty_cache()
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=d["capacity"],
        accelerated=True,
        retain_prefill=True,
        rust_delta=True,
    ) as runner:
        ev.check(
            runner.predictor is None and runner.head is None,
            "No speculation or vocabulary screening",
        )
        d["traces"] = r.runner_stamp(runner, tok)
        study.equal(d["traces"], control["traces"], "Native Transformer experts")
        print("traces", a.mode, a.profile, "pass", flush=True)
        if a.mode == "selected":
            corpus(model, tok, a.private, d, control)
        start = r.clock()
        with api.front.observe(graph_only=True) as calls:
            worker = runner.batch(
                check.queue.WIDTH, skip_idle=True, **check.queue.PANELS
            )
        d["calls"] = [
            n
            for n in calls
            if "panel_i8_" in n
            or n.startswith(("mixer_", "w3_", "w2_", "p4_", "mixed_", "capture_tiled_"))
        ]
        study.equal(d["calls"], check.expected(layout, a.mode), "Graph operations")
        worker.set_prefill_group(check.queue.GROUP)
        worker.enable_compact_tail()
        d.update(
            setup_ns=r.clock() - start,
            width=worker.width,
            group=worker.prefill_group,
            panels=check.queue.PANELS,
            tiers=[w.width for w in worker._tails],
            prefill_bytes=runner.prefill_bytes,
            gate_kv_bytes=runner.gate_kv_bytes,
            delta_bytes=runner.delta_bytes,
        )
        print("graphs", d["width"], d["tiers"], flush=True)
        answers(a, worker, tok, work, d)
        if other is not None:
            for k in ("results", "cache", "moves"):
                study.equal(d[k], other[k], "Full queue " + k)
        d["runs"] = []
        for reverse in (False, True):
            rows = {}
            for name, (_, _, limit) in check.queue.fifo.SPLITS.items():
                order = check.queue.fifo.inputs(name, 4 if reverse else 0)
                row = queue.timed(worker, work, order, limit)
                check.queue.segment(row, d["results"], name, reverse)
                rows[name] = row
                print(
                    a.profile, a.mode, reverse, name, row["total_ns"] / 1e9, flush=True
                )
            d["runs"].append(rows)
    d["restored"] = decoded(api, model)
    study.equal(d["restored"], d["before"], "Changed operands after replay")


@torch.inference_mode()
def run(a):
    r.setup()
    refs = check.references(a.inputs, True)
    folder = a.folder / a.profile
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (a.mode + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use a new output")
    layout = refs["plans"]["plans"][a.profile]
    control = other = None
    if a.mode != "native":
        control = ev.read(folder / "native.json")
        check.native(control, refs, a.profile, True)
        if a.mode == "selected":
            other = ev.read(folder / "oracle.json")
            check.audit(other, refs, a.profile, "oracle", control, True)
    tok, work = many_run.inputs(a.root, refs["base"], range(450))
    api, _, att, rms = dash.modules()
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        mode=a.mode,
        hashes=refs["hashes"],
        weights=check.widths.SOURCE,
        mask=layout["stats"]["mask_sha256"],
        control=refs["base"]["verified"],
        protocol=refs["base"]["protocol"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    if a.mode == "selected":
        model = api.load_expert_mix(
            a.root, *source(a), layout["mask"], hashes=refs["hashes"]
        )
    else:
        model = independent(a, api, refs, d, layout)
    d["load_ns"] = r.clock() - start
    print(
        a.profile,
        a.mode,
        "loaded",
        d["load_ns"] / 1e9,
        "peak GiB",
        torch.cuda.max_memory_allocated() / 2**30,
        flush=True,
    )
    torch.cuda.empty_cache()
    if a.mode == "native":
        d["traces"] = r.native_stamp(model, tok)
        print("native traces", flush=True)
        corpus(model, tok, a.private, d)
    else:
        run_queue(a, d, api, att, rms, model, layout, tok, work, control, other)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    if a.mode == "native":
        check.native(d, refs, a.profile, True)
    else:
        check.audit(d, refs, a.profile, a.mode, control, True)
        if other is not None:
            check.proof(other, d)
    pending.rename(path)
    print("verified", a.profile, a.mode, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("mode", choices=("native", *check.MODES))
    run(p.parse_args())
