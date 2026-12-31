"""Exercise the two PR #5 suggestions on CPU with a fake second device and clock."""

import argparse
import csv
import hashlib
import io
import json
import runpy
import statistics
import subprocess
import sys
import tempfile
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

SOURCE = Path("kernels/qwen35-gdn-gb10/time_gdn_prefill.py")
DATA = Path("reports/qwen35-gdn-gb10/timings.csv")
PATCH = Path(__file__).with_name("prefill.diff")


def read(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected input " + path.name)
    return data


class Device(str):
    @property
    def type(self):
        return self.split(":")[0]


def execute(script, latencies, device, order=1, output=None, *, patched):
    # No GPU or framework imports. Inspect the actual script's call arguments.
    gpu = Device(device)
    events = []

    def record(*args):
        events.append(args)

    ticks = iter(t for n in latencies for t in (0, n))

    def clock():
        record("clock")
        return next(ticks)

    class GatedDeltaNet:
        def forward(self):
            pass

    class Model:
        use_kernels = True
        config = NS(get_text_config=lambda: NS(vocab_size=50000))
        device = gpu

        def eval(self):
            return self

        def modules(self):
            return [GatedDeltaNet()]

        def __call__(self, *, input_ids, use_cache, logits_to_keep):
            record("call", input_ids, use_cache, logits_to_keep)

    def fake_ids(low, high, shape, *, generator):
        return NS(to=lambda where: (low, high, shape, generator, where))

    mapping = {"Qwen3_5GatedDeltaNet": {Device("cuda"): 1, Device("cpu"): 2}}
    replacements = {
        "torch": NS(
            inference_mode=nullcontext,
            Generator=lambda: NS(manual_seed=lambda seed: seed),
            bfloat16=object(),
            randint=fake_ids,
            cuda=NS(synchronize=lambda d=None: record("sync", d)),
        ),
        "transformers": NS(
            AutoModelForCausalLM=NS(from_pretrained=lambda *a, **kw: Model())
        ),
        "transformers.integrations.hub_kernels": NS(
            get_kernel_mapping_transformers=lambda: mapping
        ),
        "peft": NS(
            PeftModel=NS(
                from_pretrained=lambda m, *a, **kw: NS(merge_and_unload=lambda: m)
            )
        ),
    }
    args = [str(script), "--device", device, "--merge-adapter"]
    if order in (1, 4):
        args.append("--without-atlas")
    if output is not None:
        args.extend(["--jsonl", str(output), "--run-order", str(order)])
    out = io.StringIO()
    with (
        patch.dict(sys.modules, replacements),
        patch.object(sys, "argv", args),
        patch("time.perf_counter_ns", side_effect=clock),
        patch("time.perf_counter", side_effect=lambda: clock() / 1e9),
        redirect_stdout(out),
        redirect_stderr(io.StringIO()),
    ):
        runpy.run_path(str(script), run_name="__main__")
    expected = []
    sync = [("sync", gpu if patched else None)] if gpu.type == "cuda" else []
    for n in (512, 2048, 8192):
        call = ("call", (10, 30000, (1, n), 1 + n, gpu), False, 1)
        expected += [call, call] + [*sync, ("clock",), call, *sync, ("clock",)] * 5
    if events != expected or next(ticks, None) is not None:
        raise ValueError("Wrong device, seed, forward calls or timing order")
    return out.getvalue()


def run(checkout, root):
    script = root / SOURCE
    script.parent.mkdir(parents=True)
    script.write_bytes(
        read(
            checkout / SOURCE,
            "ef05e1afcb2f03d090c7adac9b6961d4757417a8d99be91a6d70ee04f3c673f6",
        )
    )
    raw = read(
        checkout / DATA,
        "cc28ea0153f891791142b8ef1d17e21c6422a04ac2fd6a103077365ac1a743e5",
    )
    rows = list(csv.DictReader(io.StringIO(raw.decode())))

    def ns(order):
        group = sorted(
            (r for r in rows if int(r["run_order"]) == order),
            key=lambda r: (int(r["input_tokens"]), int(r["repeat"])),
        )
        return [round(Decimal(r["latency_ms"]) * 1_000_000) for r in group]

    old = execute(script, ns(2), "cuda:1", 2, patched=False)
    content = read(
        PATCH, "1492d54f848c4154a178fadf880da80c826d76bbb934e80352b9d1e899960891"
    )
    subprocess.run(
        ["git", "apply", "--whitespace=error", "-"], input=content, cwd=root, check=True
    )
    read(script, "2f36fb48d58f049b45cb54f025c22589fa80777e6fcb67c9c86d1f9984657e81")
    if execute(script, ns(2), "cuda:1", 2, patched=True) != old:
        raise ValueError("Different console display")
    execute(script, ns(3), "cpu", 3, patched=True)
    emitted = []
    for order in range(1, 5):
        log = root / f"run{order}.jsonl"
        execute(script, ns(order), "cuda:1", order, log, patched=True)
        lines = log.read_bytes()
        parsed = [json.loads(row) for row in lines.splitlines()]
        for i, (n, row) in enumerate(zip(ns(order), parsed, strict=True)):
            length = (512, 2048, 8192)[i // 5]
            if row != {
                "run_order": order,
                "merge_adapter": True,
                "model": "autotrust/AutoTrust-Decider-Mini-9B",
                "revision": "7ac669b8fb476ba926491e3d1c39f9330d68dbed",
                "without_atlas": order in (1, 4),
                "device": "cuda:1",
                "input_tokens": length,
                "seed": length + 1,
                "repeat": i % 5 + 1,
                "latency_ns": n,
            }:
                raise ValueError("Wrong trial")
        emitted.append([row["latency_ns"] for row in parsed])
        try:
            execute(script, ns(order), "cuda:1", order, log, patched=True)
        except SystemExit as exc:
            if exc.code != 2 or log.read_bytes() != lines:
                raise ValueError("Unexpected file handling") from exc
        else:
            raise ValueError("Accepted an existing file")

    def summary(f):
        return statistics.mean(
            statistics.median(f(t / 1e6) for t in r[:5]) for r in emitted[1:3]
        )

    full = f"{summary(float):.2f}"
    rounded = f"{summary(lambda x: round(x, 1)):.2f}"
    if (full, rounded) != ("219.57", "219.60") or sum(map(len, emitted)) != 60:
        raise ValueError("Incorrect aggregate")
    print(
        "Simulated cuda:1 and CPU · 60/60 integer times · 512 Atlas",
        full,
        "vs",
        rounded,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout", type=Path)
    with tempfile.TemporaryDirectory() as folder:
        run(cli.parse_args().checkout, Path(folder))
