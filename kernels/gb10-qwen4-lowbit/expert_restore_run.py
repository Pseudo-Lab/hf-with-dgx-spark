"""Audit post-generation expert matrices and mapped n-gram rows against CPU file reads.

Every launch checks one fresh full model. This is an offline correctness
test. It contributes no samples to the startup or throughput tables.
"""

import argparse
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import delta_scan_run as scan
import evidence as ev
import expert_pages_run as pages
import expert_restore_check as check
import expert_rows_run as core
import record as r
import retrieval_check
import search_check
import study


class Compare:
    """D2H from real output into reusable pinned storage, SHA-256 on CPU."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.pending = []
        self.ready = []
        self.results = []

    def finish(self):
        task, buf = self.pending.pop(0)
        self.results.append(task.result())
        self.ready.append(buf)

    def compare(self, src, actual, index):
        ev.check(
            src.dtype == actual.dtype == torch.bfloat16
            and src.shape == actual.shape
            and actual.is_cuda
            and src.device.type == "cpu"
            and src.is_contiguous(),
            "Different matrix layout",
        )
        if len(self.pending) == 3:
            self.finish()
        if not self.ready:
            self.ready.append(
                torch.empty(
                    1 << 29, dtype=torch.bfloat16, device="cpu", pin_memory=True
                )
            )
        buf = self.ready.pop()
        data = buf[: src.numel()].view(src.shape)
        # Never target a checkpoint mapping from a device write.
        data.view(torch.int16).copy_(actual.view(torch.int16))
        ev.check(
            torch.equal(data.view(torch.int16), src.view(torch.int16)),
            f"Different restored bits at {index}",
        )
        self.pending.append((self.pool.submit(r.checksum, data), buf))

    def flush(self):
        while self.pending:
            self.finish()
        result, self.results = self.results, []
        return result


def audit_tables(model, reader, loader, refs, device, proc):
    layers = model.model.language_model.layers
    for i, ref in enumerate(refs):
        experts = layers[i // 2].mlp.experts
        actual = (experts.down if i % 2 else experts.up).restore()
        src = reader.tensor(
            ref["identity"]["key"], tuple(actual.shape), torch.bfloat16, backend="mmap"
        )
        proc.compare(src, actual, i)
        del actual, src
        if i % 16 == 15:
            print("restored projections", i + 1, flush=True)
    experts = proc.flush()
    ev.check(experts == [v["checkpoint"] for v in refs], "Different expert SHA-256")

    table = layers[1].ple.ple_embedding.ngram_embedding
    gen = torch.Generator(device="cpu").manual_seed(741)
    n = check.HEIGHT
    samples = []
    captured = []
    ids = torch.zeros(check.PROBES, dtype=torch.int64, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = table(ids)
    for i in range(128):
        # Eager and replayed lookups below the prefault threshold, before opening
        # a new view for this part. Residency is deliberately unspecified.
        start = n * i
        idx = torch.randint(n, (check.PROBES,), generator=gen)
        probe = table((idx + start).to(device)).view(torch.int16).cpu()
        ids.copy_(idx + start)
        graph.replay()
        replay = result.view(torch.int16).cpu()
        ev.check(torch.equal(replay, probe), f"Graph row mismatch at {i}")
        captured.append(r.checksum(replay))
        key = f"{loader.NGRAM}.shard_{i}.weight"
        src = reader.tensor(key, (n, 128), torch.bfloat16, backend="mmap")
        ev.check(
            torch.equal(probe, src.view(torch.int16)[idx]),
            f"Different probe bits at {i}",
        )
        samples.append(r.checksum(probe))
        # Read all file pages on CPU before the exhaustive lookup. This
        # isolates the latter from cold random I/O with millions of pages.
        src.view(-1).view(torch.uint8)[::4096].clone()
        src.view(-1)[-1:].clone()
        actual = table(torch.arange(start, start + n, device=device))
        proc.compare(src, actual, key)
        del actual, src
        if i % 32 == 31:
            print("checked n-gram shards", i + 1, flush=True)
    graph.reset()
    return {
        "experts": experts,
        "grams": proc.flush(),
        "probes": samples,
        "graph_probes": captured,
        "gram_transport": "cpu-host-node",
    }


@torch.inference_mode()
def main(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    path = a.folder / f"{a.slot}.json"
    tmp = path.with_suffix(".pending")
    ev.check(not path.exists() and not tmp.exists(), "Choose a fresh output")
    refs, reference = check.references(a)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        slot=a.slot,
        options=check.pages.options(a.slot),
        native=ev.fingerprint(refs[1]),
        mapped=ev.fingerprint(reference),
        settings=check.settings(),
        corpus=accuracy.WIKI_SHA,
        input=check.pages.model.old.scan.INPUTS[check.KEY],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    x = scan.source(accuracy.corpus(tok), check.KEY)
    api, _, att, rms = dash.modules()
    loader = importlib.import_module(api.__name__ + ".loader")
    if a.pinned:
        d["options"]["pinned_experts"] = True
    with pages.watch(api, d, use_pinned=a.pinned):
        model = api.load_lossless(a.root, **d["options"])
    pages.old.prepare(api, model)
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        with att.rust_scan() as calls:
            d["proof"] = core.generate(runner, x, None, check.KEY)["proof"]
        d["calls"] = dict(calls)
        d["cache"] = {}
        for key, t in r.from_runner(runner, runner.length):
            d["cache"].setdefault(key, []).append(r.checksum(t))
        r.save(tmp, d)
        print(
            "native proof",
            d["proof"] == refs[1]["cases"][check.KEY]["proof"],
            flush=True,
        )
        proc = Compare()
        try:
            d.update(
                audit_tables(
                    model,
                    loader._Shards(a.root),
                    loader,
                    reference["experts"],
                    x.device,
                    proc,
                )
            )
        finally:
            proc.pool.shutdown(wait=True)
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    check.validate(d, a.slot, refs, reference, True, host=True, pinned=a.pinned)
    tmp.rename(path)
    print("verified", a.slot, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("slot", type=int, choices=check.SLOTS)
    p.add_argument(
        "--pinned",
        action="store_true",
        help="Test pinned staging with the original failure case at slot 5",
    )
    check.args(p)
    p.set_defaults(git=True)
    args = p.parse_args()
    if args.pinned and args.slot != 5:
        p.error("Use slot 5 with --pinned")
    main(args)
