"""Isolate first-touch and repeated generation on privately copied n-gram shards."""

import argparse
import json
import mmap
import resource
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, nullcontext
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import evidence as ev
import gram_pages_check as pages
import gram_pages_run as copies
import graph_grams_check as legacy


def protocol(a):
    if a.ahead:
        import ahead_grams_check

        return ahead_grams_check
    return legacy


def sample(host):
    counts = host.graph_counters()
    counts["major"] = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    counts["read_bytes"] = int(
        next(
            line.split()[1]
            for line in Path("/proc/self/io").read_text().splitlines()
            if line.startswith("read_bytes:")
        )
    )
    return counts


def worker(a, ref):
    import basalt_speed_run as base
    import context_run as context
    import dash_run
    import record as r
    import retrieval_check
    import search_check
    import study
    import torch
    from transformers import AutoTokenizer

    check = protocol(a)
    state = ev.read(a.root / ".before.json")
    pages.private_files(state, a.slot)
    mode = check.ORDER[a.slot]
    r.setup()
    raw = check.link.dense.bench.tokens(a.fixtures)
    fixtures = check.link.dense.bench.manifest(raw)
    study.equal(fixtures, ref["fixtures"], "Changed fixtures")
    path = a.folder / f"{a.slot}.json"
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use a new result folder")
    cfg = check.policy(mode)
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.SOURCES)}
    )
    d.update(
        config=cfg,
        before=state,
        fixtures=fixtures,
        reference=ref["verified"],
        target=ref["target"],
        visits={},
        proof={},
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    with torch.inference_mode():
        tok = AutoTokenizer.from_pretrained(
            a.root / "tokenizer-compat", local_files_only=True
        )
        prompts = {
            k: torch.tensor([raw[k]], device="cuda", dtype=torch.long)
            for k in check.link.CASES
        }
        torch.cuda.reset_peak_memory_stats()
        api, binary, att, rms = dash_run.modules()
        model = context.staged_model(api, a.root)
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
        draft = api.load_mtp(
            a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
        )
        with (
            att.rust_window(),
            api.front.reuse_preflight(shared=a.ahead, device=a.ahead) as preflight,
            api.ahead_grams() if cfg.get("ahead_grams") else nullcontext(),
            api.front.observe(graph_only=True)
            if a.ahead
            else nullcontext() as captures,
            api.front.linked_state(),
            api.front.linked_bf16(),
            api.front.linked_shared(),
            api.front.linked_rows("fused"),
            api.front.linked_vocab32(),
            api.front.linked_vocab128(),
            api.front.linked_qsa(fixed=8)
            if a.ahead
            else api.front.linked_qsa(bands=True),
            att.compact_suffix(),
            api.graph_gram_reads(cfg["graph_grams"]),
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                capacity=cfg["capacity"],
                retain_prefill=True,
                draft=draft,
                window_limit=cfg["window"],
                **cfg["settings"],
            ) as runner,
        ):
            if a.ahead:
                d.update(
                    preflight=list(preflight), ahead_calls=captures.count("early_grams")
                )
            ev.check(runner.head is None, "Expected a full head")
            study.equal(
                ev.fingerprint(r.runner_stamp(runner, tok)),
                d["target"],
                "Changed BF16 trace",
            )
            runner.enable_suffix(
                wide=True,
                series=True,
                double=True,
                quad=True,
                octet=True,
                periodic=True,
            )
            host = import_module(api.__name__ + ".mapped_grams")
            for visit in check.VISITS:
                rows = d["visits"][visit] = []
                for k, x in prompts.items():
                    torch.cuda.synchronize()
                    before = sample(host)
                    gold = ref["proof"][k]
                    row = base.timed(runner, x, gold, k)
                    torch.cuda.synchronize()
                    after = sample(host)
                    if a.ahead:
                        import cycle_width_run

                        row.update(cycle_width_run.trace(runner))
                    else:
                        row.update(
                            base.history(runner, check.link.CONTROL, gold["tokens"])
                        )
                    row.update(
                        case=k,
                        groups=list(runner.qsa_groups),
                        paired=list(runner.paired_steps),
                        io={key: after[key] - v for key, v in before.items()},
                    )
                    counts = check.verify_row(row, k, gold, ref, mode)
                    rows.append(row)
                    print(
                        a.slot, visit, k, counts["wall_tps"], counts["io"], flush=True
                    )
            # Do not warm the generation workloads by collecting logits first.
            for k, x in prompts.items():
                proof = base.proof(runner, x, k, tok)
                study.equal(proof, ref["proof"][k], "Changed raw outputs " + k)
                d["proof"][k] = proof
                print("exact", a.slot, k, proof["tokens"], flush=True)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(ev.read(pending), a.slot, ref, True)
    pending.rename(path)


def experiment(a):
    check = protocol(a)
    a.folder.mkdir(parents=True, exist_ok=True)
    area = a.scratch or a.folder
    ev.check(
        shutil.disk_usage(area).free
        >= sum(k[0] for k in pages.FILES.values()) + 24 * 2**30,
        "Need space for 11 temporary files and 24 GiB free",
    )
    ev.check(mmap.PAGESIZE == 4096, "Expected 4 KiB Linux pages")
    refs = check.profiles.gold(a.inputs, "bf16")
    for i in range(len(check.ORDER)):
        path = a.folder / f"{i}.json"
        if path.exists():
            check.audit(ev.read(path), i, refs, True)
        else:
            ev.check(
                not path.with_suffix(".pending").exists(),
                "Inspect incomplete run first",
            )
    with (
        TemporaryDirectory(prefix="graph-grams-", dir=area) as work,
        ExitStack() as stack,
    ):
        dest = Path(work)
        source = a.root.resolve(strict=True)
        for name in (
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "tokenizer-compat",
            *(f"model-{i:05d}-of-00033.safetensors" for i in range(12, 34)),
        ):
            (dest / name).symlink_to(source / name)
        files = {}
        for name, spec in pages.FILES.items():
            f = stack.enter_context((dest / name).open("x+b"))
            copies.copy(source / name, f, spec)
            files[name] = f
            print("verified copy", name, flush=True)
        for i in range(len(check.ORDER)):
            if (a.folder / f"{i}.json").exists():
                continue
            for _ in range(5):
                counts = copies.drop_copies(files)
                if not any(counts.values()):
                    break
                time.sleep(1)
            state = {
                "slot": i,
                "resident": counts,
                "page": mmap.PAGESIZE,
                "files": pages.FILES,
            }
            pages.private_files(state, i)
            (dest / ".before.json").write_text(json.dumps(state))
            cmd = [
                sys.executable,
                "-Bu",
                __file__,
                str(dest),
                str(a.fixtures),
                str(a.inputs),
                str(a.folder),
                *(["--ahead"] if a.ahead else []),
                "--worker",
                str(i),
            ]
            subprocess.run(cmd, check=True)
            check.audit(ev.read(a.folder / f"{i}.json"), i, refs, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fixtures", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--scratch", type=Path)
    p.add_argument(
        "--ahead",
        action="store_true",
        help="Compare ordinary, recent and overlapped reads with 512-position blocks",
    )
    p.add_argument(
        "--worker",
        dest="slot",
        type=int,
        help=argparse.SUPPRESS,
    )
    a = p.parse_args()
    if a.slot is not None and not 0 <= a.slot < len(protocol(a).ORDER):
        p.error("Unknown worker")
    if a.slot is None:
        experiment(a)
    else:
        worker(a, protocol(a).profiles.gold(a.inputs, "bf16"))
