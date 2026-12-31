"""Eight DGPP essay prompts on KREW's fixed BF16 and W3 profiles. No server."""

import argparse
from collections import Counter
from pathlib import Path

import accelerated
import accuracy
import context_run
import dash_run
import dgpp_slots_check as check
import evidence as ev
import record as r
import retrieval_check
import search_check
import slot_order_run as common
import study
import torch
from transformers import AutoTokenizer, BatchEncoding


def prompts(a, cfg):
    path = a.root / "tokenizer-compat"
    for field, name in (
        ("tokenizer", "tokenizer.json"),
        ("template", "chat_template.jinja"),
    ):
        ev.check(study.file_hash(path / name) == cfg[field], "Changed tokenizer")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = check.peer.encode(a.peer, tok)
    x = {}
    for key, row in zip(check.REQUESTS, ids, strict=True):
        n, h = check.REQUESTS[key]
        ev.check(len(row) == n and ev.fingerprint(row) == h, "Different chat IDs")
        v = torch.tensor([row], dtype=torch.long, device="cuda")
        x[key] = BatchEncoding({"input_ids": v, "attention_mask": torch.ones_like(v)})
    return tok, x


def measure(worker, x, keys):
    inputs = [x[k].input_ids.clone() for k in keys]
    start = r.clock()
    seqs, _ = worker.generate_queue(inputs, check.N)
    ns = r.clock() - start
    return {
        "slots": keys,
        "ns": ns,
        "outputs": [accuracy.digest(row) for row in seqs],
        "commits": ["".join(map(str, v)) for v in worker.commits],
    }


def observe(model, mods, tok, x, d, root, *, group):
    api, binary, att, rms = mods
    cfg = d["config"]
    draft = (
        api.load_mtp(
            root,
            depth=cfg["depth"],
            adaptive=False,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
        )
        if group
        else None
    )
    with (
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            **cfg["settings"],
        ) as runner,
        common.nonstop(runner),
    ):
        ev.check(runner.head is None, "All vocabulary logits required")
        if not group:
            d["serial"] = {}
            for k, v in x.items():
                d["serial"][k] = common.solo(runner, tok, k, v, spec=check)
                print("serial", k, d["serial"][k]["eos"][:1], flush=True)
            return
        with api.front.observe(graph_only=True) as hits:
            worker = runner.concurrent_mtp(
                check.WIDTH,
                shared_qo=cfg["shared_qo"],
                shared_routes=cfg["shared_routes"],
                bf16_tiles=cfg["bf16_tiles"],
                fixed=True,
            )
        d["graph"] = {
            "windows": worker.windows,
            "resident": runner.prefill_bytes,
            "calls": dict(Counter(hits)),
        }
        check.previous.cohorts.capture(d["graph"], d["profile"], check.WIDTH, "deep")
        d["runs"] = []
        for j in (0, 1):
            keys = check.order(j)
            torch.manual_seed(42)
            sample = common.replay(worker, tok, x, keys, spec=check)
            check.check_slot(sample, j, d["serial"])
            d["runs"].append(sample)
            print(
                "exact",
                j,
                len(sample["commits"]),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        d["timings"] = []
        for j in check.ORDER:
            sample = measure(worker, x, check.order(j))
            d["timings"].append(sample)
            print("replay", j, sample["ns"], flush=True)
        print("timings", check.timing(d["timings"], d["serial"], d["runs"]), flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    path = a.folder / (a.profile + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Choose new outputs")
    torch.cuda.reset_peak_memory_stats()
    cfg = check.config(a.profile, a.inputs)
    tok, x = prompts(a, cfg)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCE)])
    d.update(
        config=cfg,
        profile=a.profile,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        weights=ev.REVISION,
    )
    torch.manual_seed(42)
    if a.profile == check.NATIVE:
        model = r.b.load_model(a.root)
        key = check.TARGET
        d["serial"] = {key: common.native(model, tok, key, x[key], spec=check)}
    else:
        mods = dash_run.modules()
        api = mods[0]
        if a.profile == check.DENSE:
            model = context_run.staged_model(api, a.root)
            api.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
        else:
            cache = a.private / (check.W3 + ".safetensors")
            d["weights"] = study.file_hash(cache)
            ev.check(
                d["weights"]
                == check.previous.spark.gold(a.inputs, "w3-shared")["source"],
                "Wrong weights",
            )
            model = api.load_cache(a.root, cache)
            api.prepare_(model, rust_w3=True)
        for group in (False, True):
            observe(model, mods, tok, x, d, a.root, group=group)
            accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, a.profile, a.inputs, git=True)
    if a.profile == check.DENSE:
        study.equal(
            d["serial"][check.TARGET],
            ev.read(a.folder / (check.NATIVE + ".json"))["serial"][check.TARGET],
            "Native mismatch",
        )
    r.save(pending, d)
    study.equal(d, ev.read(pending), "Record changed on disk")
    pending.rename(path)
    print("complete", a.profile, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder", "peer"):
        p.add_argument(k, type=Path)
    p.add_argument("--profile", choices=check.PROFILES, required=True)
    run(p.parse_args())
