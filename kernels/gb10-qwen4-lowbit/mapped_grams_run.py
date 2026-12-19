"""Compare startup and first/repeat prompts with resident or file-backed BF16 n-grams."""

import argparse
import importlib
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import delta_scan_run as scan
import evidence as ev
import expert_rows_run as core
import lossless_import_run as old
import mapped_grams_check as check
import record as r
import retrieval_check
import search_check
import study


def memory():
    def kib(name):
        return {
            k: int(v.split()[0])
            for row in Path(name).read_text().splitlines()
            if row.endswith(" kB")
            for k, v in [row.split(":", 1)]
        }

    system = kib("/proc/meminfo")
    task = kib("/proc/self/status")
    return {
        "available_kib": system["MemAvailable"],
        "cached_kib": system["Cached"],
        "file_rss_kib": task["RssFile"],
        "anon_rss_kib": task["RssAnon"],
    }


@torch.inference_mode()
def run(a, *, spec=check, private=None, hints=None, observe_import=None):
    r.setup()
    path = a.folder / f"{a.slot}.json"
    pending = path.with_suffix(".pending")
    ev.check(not pending.exists() and not path.exists(), "Choose a fresh output")
    refs = spec.control(a)
    d = r.environment([retrieval_check.source(k) for k in sorted(spec.SOURCES)])
    d.update(
        slot=a.slot,
        options=spec.options(a.slot),
        native=ev.fingerprint(refs[1]),
        packed=ev.fingerprint(refs[2]),
        settings=check.old.scan.rows.settings(check.old.PROFILE),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        cases=[],
    )
    if hints is not None:
        d.update(private=private, hints=hints)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    inputs = {k: scan.source(stream, k) for k in check.KEYS}
    api, _, att, rms = dash.modules()
    module = importlib.import_module(api.__name__ + ".mapped_grams")
    ev.check(module._LIVE is None, "A fresh process is required")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    d["before"] = memory()
    t = d["timing"] = {"before": old.counters()}
    with observe_import(api, d) if observe_import is not None else nullcontext():
        start = r.clock()
        model = api.load_lossless(a.root, **d["options"])
        t["load_ns"] = r.clock() - start
    t["peak_load"] = torch.cuda.max_memory_allocated()
    t["loaded"] = old.counters()
    # Inspect the portable layout before prepare_ converts expert and QKV tiles.
    d["tables"], d["bytes"] = old.inventory(api, model)
    begin = r.clock()
    old.prepare(api, model)
    t["prepare_ns"] = r.clock() - begin
    t["peak_both"] = torch.cuda.max_memory_allocated()
    t["prepared"] = old.counters()
    d["prepared"] = memory()
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        for key in check.KEYS * 2:
            with (
                att.rust_scan() as calls,
                api.prefetch_grams(hints)
                if hints is not None
                else nullcontext() as pages,
            ):
                if not d["cases"]:
                    t["start_ns"] = r.clock() - start
                row = core.generate(runner, inputs[key], None, key)
            if hints is not None:
                row["pages"] = dict(pages)
            row.update(
                input=check.old.scan.INPUTS[key],
                calls=dict(calls),
                host=old.counters(),
                memory=memory(),
            )
            ev.check(
                row["proof"] == refs[1]["cases"][key]["proof"], "Different BF16 output"
            )
            d["cases"].append(row)
            r.save(pending, d)
            print(
                a.slot,
                key,
                row["first_ns"],
                row["total_ns"],
                row["peak"],
                row["memory"],
                flush=True,
            )
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    if type(table) is module._Rows:
        ev.check(module._LIVE is not None, "Missing mapped n-grams")
        d.update(
            mapped_bytes=table.num_embeddings * table.embedding_dim * 2,
            address_bytes=module.PARTS * 8,
            gram_transport="cpu-host-node",
        )
    else:
        ev.check(
            type(table) is api.lossless.VerbatimEmbedding and module._LIVE is None,
            "Unexpected n-grams",
        )
        d.update(mapped_bytes=0, address_bytes=0)
    d["verified"] = ev.fingerprint(d)
    print(spec.audit(d, a.slot, refs, True), flush=True)
    r.save(pending, d)
    pending.rename(path)
    print("verified", a.slot, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("slot", type=int, choices=range(len(check.ORDER)))
    check.args(p)
    p.set_defaults(git=True)
    run(p.parse_args())
