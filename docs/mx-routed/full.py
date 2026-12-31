"""Private, single-process text experiment with a W4 expert bank.

Keep the original router, shared expert, residual and reduction policy.
Replace every routed projection in the prefill and decoder, and check
the interception order before accepting any sample. No plugin is installed.
"""

import argparse
import hashlib
import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import accuracy
import basalt_speed_run as speed
import dash_run
import evidence as ev
import final_eval
import holdout
import record as r
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grouped import Device, bank, require
from host_cache import shared_weights

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HOST = "c61077ed77034389e21f8a72deae5463674a5c6f89fc66ee0fcde822bb839c57"
SMOKE = (0, 54, 108, 158, 196, 250, 251)
LAYERS = list(range(40))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(folder):
    path = folder / "manifest.json"
    records = json.loads(path.read_bytes())
    require(len(records) == 40, "Incomplete expert layers")
    for i, row in enumerate(records):
        require(
            row == json.loads((folder / f"layer-{i:02}.json").read_bytes())
            and row["revision"] == REVISION
            and row["layer"] == i
            and row["bits"] == 4
            and row["sources"] == records[0]["sources"],
            "Wrong expert cache",
        )
    return sha(path)


@contextmanager
def accumulate():
    # For the expanded control only, disallow reduced-precision intermediate
    # sums. Keep the ordinary Qwen4 setting for the rest of the model.
    config = torch.backends.cuda.matmul
    before = (
        config.allow_bf16_reduced_precision_reduction,
        config.allow_bf16_reduced_precision_reduction_split_k,
    )
    try:
        config.allow_bf16_reduced_precision_reduction = (False, before[1])
        yield
    finally:
        config.allow_bf16_reduced_precision_reduction = before


class Workload:
    def __init__(self, runner, dev, path):
        self.dev = dev
        self.runner = runner
        self.weights = {}
        self.layers = {}
        for i, layer in enumerate(runner.text.layers):
            exp = layer.mlp.experts
            self.weights[exp.up] = bank(path, i)
            self.layers[exp.up] = (i, exp.down)
        require(
            len(self.layers) == 40
            and sum(v.numel() for pair in self.weights.values() for v in pair)
            == 15 << 30,
            "Incomplete weights",
        )
        require(
            runner.head is None
            and runner.predictor is None
            and not runner._prefill_graphs
            and not runner.cpu
            and runner.front is not None
            and runner._ready(),
            "Use a resident, single-token decoder",
        )
        self.original = runner.graph, runner.logits
        pkg = type(runner).__module__.rsplit(".", 1)[0]
        self.moe = importlib.import_module(pkg + ".moe")
        self.front = importlib.import_module(pkg + ".front")
        self.checks = importlib.import_module(pkg + ".checks")
        self.graphs = {}
        self.history = []
        self.steps = []
        self.multi = []
        self.building = False
        self.mode = None

    def routed(self, x, ids, weights, up, down, act):
        layer, expected = self.layers[up]
        require(
            down is expected
            and 12 < len(x) <= 2048
            and self.front._ACTIVE.get() is self.runner.front
            and self.mode is not None,
            "Unexpected prompt dispatch",
        )
        self.history.append(layer)
        if self.mode == "expanded":
            with accumulate():
                y, order = self.dev.sorted(x, self.weights[up], ids, reference=True)
        else:
            y, order = self.dev.sorted(x, self.weights[up], ids, tile=16)
        inverse = order.argsort().int()
        return self.front._reduce(self.runner.front, y, weights, inverse)

    def block(self, op, x, tables, packed=None, *, binding=None):
        n = x.size(0)
        up = op.experts.up
        layer, down = self.layers[up]
        require(
            (2 <= n <= 8 if self.building else n == 1)
            and down is op.experts.down
            and self.mode is not None,
            "Unexpected decode dispatch",
        )
        if self.building:
            self.multi.append((n, layer))
        else:
            self.steps.append(layer)
        values, weights, gates, ids = self.moe._prepare(op, x, tables, packed)
        flat = x.view(n, 2048)
        if self.mode == "expanded":
            with accumulate():
                y = self.dev.single_token(flat, self.weights[up], ids, reference=True)
        elif self.mode == "tile":
            y = self.dev.single_token(flat, self.weights[up], ids)
        else:
            y = self.dev.vector(flat, self.weights[up], ids, self.mode)
        out = torch.empty_like(x)
        self.moe._combine[(16, n)](
            y,
            gates,
            values,
            weights,
            tables[1],
            out,
            None,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return out

    def body(self):
        self.steps.clear()
        logits = self.runner._body()
        require(self.steps == LAYERS, "An expert layer bypassed graph capture")
        self.steps.clear()
        return logits

    def absorb(self):
        require(self.history == LAYERS and not self.steps, "A prompt bypassed W4")
        self.history.clear()

    def capture(self):
        runner = self.runner
        ids = (torch.arange(17, device=runner.device) * 321 + 241).view(1, -1)
        initial = runner._prefill(ids).cache
        self.absorb()
        runner.token.fill_(121)
        runner._load(initial, 17)
        stream = torch.cuda.Stream(device=runner.device)
        stream.wait_stream(runner.stream)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.body()
        runner.stream.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        mark = self.checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                logits = self.body()
        finally:
            self.checks._CAPTURING.reset(mark)
        self.graphs[self.mode] = graph, logits

    @contextmanager
    def use(self, mode):
        runner = self.runner
        require(
            self.mode is None
            and runner.graph is self.original[0]
            and not runner.busy
            and not self.history
            and not self.steps,
            "Interleaved experiment",
        )
        self.mode = mode
        try:
            with (
                patch.object(self.front, "routed", self.routed),
                patch.object(self.moe, "block", self.block),
            ):
                if mode not in self.graphs:
                    self.capture()
                runner.graph, runner.logits = self.graphs[mode]
                require(runner._ready(), "Decoder changed")
                yield runner
        finally:
            runner.graph, runner.logits = self.original
            self.mode = None
        require(not self.history and not self.steps, "Unverified operations")


def encode(tok, case, expected):
    x = r.q.encode(tok, case[3]).input_ids
    require(
        12 < x.shape[1] <= 2049 - holdout.LIMITS[case[0]]
        and accuracy.digest(x[0].tolist()) == expected["ids_sha256"]
        and list(case[:3]) == [expected[k] for k in ("task", "subject", "row")],
        "Wrong evaluation request",
    )
    return x


def probe(work, cases, rows, tok, split, limit):
    proofs = []
    for mode in ("expanded", "tile", split):
        current = []
        with work.use(mode) as runner:
            for i in SMOKE:
                x = encode(tok, cases[i], rows[i])
                proof = speed.verify_generation(runner, x, limit)
                work.absorb()
                require(proof["tokens"] >= 2, "Missing replay")
                current.append({"index": i, "prompt": x.size(1), "proof": proof})
                if proofs:
                    require(
                        current[-1] == proofs[0][len(current) - 1],
                        f"Different proof at {i} for {mode}",
                    )
                print(
                    "check", mode, i, proof["tokens"], proof["logits"][:12], flush=True
                )
        proofs.append(current)
    require(proofs[0] == proofs[1] == proofs[2], "Different generation")
    return proofs


def time_probe(work, cases, rows, tok, split, limit, proofs):
    result = []
    for j in range(4):
        order = ["expanded", "tile", split]
        if j % 2:
            order.reverse()
        for mode in order:
            with work.use(mode) as runner:
                for expected in proofs[0][-2:]:
                    i = expected["index"]
                    x = encode(tok, cases[i], rows[i])
                    clocks = speed.time_generation(runner, x, expected["proof"], limit)
                    work.absorb()
                    print(
                        "timed",
                        mode,
                        i,
                        clocks["first_ns"],
                        clocks["total_ns"],
                        flush=True,
                    )
                    result.append({"mode": mode, "index": i, **clocks})
    return result


def one(work, tok, case, control, buffer):
    x = encode(tok, case, control)
    row, elapsed, ids = final_eval.answer(None, work.runner, tok, case, buffer)
    work.absorb()
    require(row["ids_sha256"] == control["ids_sha256"], "Changed input")
    cache = speed.cache(work.runner, x, len(ids)) if len(ids) > 1 else None
    return row, cache, elapsed, x.size(1)


def score(work, cases, base, tok, split, doc, path):
    from itertools import pairwise
    from random import Random

    rng = Random(313105)
    spans = (0, 54, 108, 158, 196, 250)
    verify = sorted(
        [rng.randrange(a, b) for a, b in pairwise(spans)]
        + [250 + 2 * j + lang for j in rng.sample(range(100), 3) for lang in (0, 1)]
    )
    samples = []
    buf = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    sampled = {}
    with work.use("expanded"):
        for i in verify:
            row, cache, _, n = one(work, tok, cases[i], base["results"][i], buf)
            sampled[i] = (row, cache, n)
            samples.append({"index": i, "result": row, "cache": cache, "prompt": n})
            print("expanded", i, row["length"], flush=True)

    doc.update(
        profile="inline4",
        protocol=base["protocol"],
        expanded=samples,
        results=[],
        seconds=[],
        cache=[],
        prompts=[],
    )
    part = path.with_suffix(".partial")
    start = r.clock()
    with work.use(split):
        for i, case in enumerate(cases):
            row, cache, duration, n = one(work, tok, case, base["results"][i], buf)
            if i in sampled:
                require((row, cache, n) == sampled[i], f"Control changed at {i}")
            doc["results"].append(row)
            doc["cache"].append(cache)
            doc["prompts"].append(n)
            doc["seconds"].append(duration)
            if (i + 1) % 10 == 0:
                r.save(part, doc)
                print(
                    "tested",
                    i + 1,
                    "time",
                    round((r.clock() - start) / 1e9, 2),
                    "tokens",
                    sum(x["length"] for x in doc["results"]),
                    "correct",
                    sum(x["correct"] for x in doc["results"]),
                    flush=True,
                )
    doc["summary"] = holdout.validate(doc, base)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "weights", "inputs", "assembler", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("smoke", "score", "mtp-smoke", "mtp"), required=True
    )
    parser.add_argument("--match", type=Path)
    parser.add_argument(
        "--split", type=int, nargs=2, choices=(1, 2, 4, 8), required=True
    )
    a = parser.parse_args()
    split = tuple(a.split)
    require(
        __debug__ and a.root.name == REVISION and not a.output.exists(),
        "Use a fresh record",
    )
    r.setup()
    meta = r.environment(
        [
            HERE / f
            for f in (
                "full.py",
                "grouped.py",
                "device.rs",
                "device.ptx",
                "host_cache.py",
            )
        ]
    )
    meta["build"] = {
        p.name: speed.study.experiment.check_build(p)
        for p in dash_run.search_check.BUILDS
    }
    host = a.private / "ring-mid.safetensors"
    meta.update(weights=manifest(a.weights), split=a.split, host=shared_weights(host))
    require(meta["host"] == HOST, "Different shared weights")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    base = ev.read(a.inputs / "holdout/reference.json")
    require(
        len(cases) == len(base["results"]) == 450
        and base["protocol"]["inputs"] == holdout.INPUT_SHA,
        "Incomplete held-out set",
    )
    print("load", a.mode, meta["weights"], flush=True)
    api, binary, att, rms = dash_run.modules()
    model = api.load_cache(a.root, host)
    api.prepare_(model, rust_w3=True)
    dev = Device(a.assembler)
    try:
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=None,
            retain_prefill=True,
            screen_head=False,
            capacity=2048,
        ) as runner:
            print("decoder", torch.cuda.max_memory_allocated(), flush=True)
            work = Workload(runner, dev, a.weights)
            print("experts", torch.cuda.max_memory_allocated(), flush=True)
            if a.mode == "smoke":
                limit = 24
                proofs = probe(work, cases, base["results"], tok, split, limit)
                meta.update(limit=limit, proofs=proofs)
                meta["timed"] = time_probe(
                    work, cases, base["results"], tok, split, limit, proofs
                )
            elif a.mode == "score":
                score(work, cases, base, tok, split, meta, a.output)
            else:
                import mtp

                mtp.trial(
                    sys.modules[__name__], work, cases, base, tok, meta, api, binary, a
                )
            torch.cuda.synchronize()
            work.graphs.clear()
            del work
    finally:
        dev.close()
    meta["peak"] = torch.cuda.max_memory_allocated()
    meta["verified"] = ev.fingerprint(meta)
    r.save(a.output, meta)
    print(a.mode, meta["verified"], meta["peak"], flush=True)


if __name__ == "__main__":
    main()
