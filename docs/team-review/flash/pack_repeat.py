"""Repeat the registered cases with separate stock, unpacked, and ported calls."""

import argparse
import csv
import importlib
import importlib.util
import os
import re
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import flash_plan as p
import heldout as h

require = p.require
HERE = Path(__file__).resolve().parent
PARENT = "14f52f78de3eefd3977902bd2a46ee6c0f34a90b9252b03e8785ea6658c5313b"
CSV = "0708577f30057e6c8a5adf8d8d6cc485a0e2ad96759902458779fbe46b0cc339"
ORIGINAL = "3aac7acc10b932b5189e3e44fed4c1311b83394579902bb4b25607cba8c3bc38"
UPSTREAM = "5207ea7c293e0d41cee1c160dae78b0629c87a0e5c9fed99dfa4da8113824a83"
PORTED = "0b25ec92a265f8b4e07b0c24d9380db0ea45a1d92affbae5614d6d18500db10c"
SM80 = "0890827a8b1d6a6b6cf8aa0cb97db06330932bc77dbde5385bdc4377c42bc374"
SM120 = "4469a2d4f906628e3cc6a0166229ab21bed7ae891338a658610c795e4c4329ca"
ARMS = ("stock", "probe", "unpacked", "ported")
BLOCKED = (
    "09f15dc2dfe34363",
    "38022bb5832b0cfd",
    "dc891ea6c9b512fd",
    "0fc6479bf7c2f5da",
    "86cff9804e99457f",
    "aa3d9f3902a89a9e",
    "6a681d6b0f745251",
    "9e9b0a6710002e88",
)
DIAG = "'cute.copy'opexpectspredtohavecompatibleshapewith:((8),(1))butgotactualpredShape:(1,(1))"


def partition(cases, arm):
    require(arm in ARMS, "Unknown run")
    h.verify_cases(cases)
    ids = [
        c["id"]
        for c in cases
        if c["shape"][3] > c["shape"][4] and c["shape"][-1] % 16 == 8
    ]
    require(tuple(ids) == BLOCKED, "Wrong partition")
    return [c for c in cases if (c["id"] in BLOCKED) == (arm != "stock")]


def verify_csv(pr):
    path = pr.parents[1] / "reports/flash-attn4-gb10/followup.csv"
    require(p.sha(path) == CSV, "Wrong upstream CSV")
    with path.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "hf"]
    require(len(rows) == 44 * 20, "Incomplete upstream CSV")
    for row in rows:
        expected = "compile" if row["id"] in BLOCKED else "ok"
        require(row["status"] == expected, "Different compiler status")


def stamp(arm):
    require(arm in ARMS and p.sha(HERE / "heldout.py") == PARENT, "Unknown protocol")
    return {
        "arm": arm,
        "parent": PARENT,
        "manifest": h.MANIFEST,
        "driver": p.sha(Path(__file__)),
        "prior_csv": CSV,
        "pack_gqa": False if arm == "unpacked" else None,
        "hf_source": ORIGINAL,
        "hf_loaded": PORTED if arm == "ported" else ORIGINAL,
        "dao_source": UPSTREAM,
        "sm80": SM80,
        "sm120": SM120,
        "persistent_jit_cache": False,
    }


def port(source, dao, dest):
    """Transfer only the two CuTe copy predicates from Dao-AILab PR 2775."""
    require(p.sha(source) == ORIGINAL and p.sha(dao) == UPSTREAM, "Unaudited PackGQA")
    require(not dest.exists(), "Refusing to replace source")
    text = source.read_text()
    for label in ("tQcQ", "tOcO"):
        start = "                    ki = " + label + "[0, 0, k][1] // elems_per_load\n"

        def region(full, start=start):
            require(full.count(start) == 1, "Ambiguous copy")
            i = full.index(start) + len(start)
            return full[i : full.index("\n                    )", i)]

        old, new = region(text), region(dao.read_text())
        require(text.count(old) == 1 and "pred.fill(" in new, "No unique predicate")
        text = text.replace(old, new)
    dest.write_text(text)
    require(p.sha(dest) == PORTED and p.sha(source) == ORIGINAL, "Unexpected edit")


@contextmanager
def implementation(stock, arm):
    """Swap the SM80/SM120 worker within this process, never the Hub cache."""
    interface = importlib.import_module(stock.flash_attn_func.__module__)
    pkg = interface.__package__
    shared = importlib.import_module(pkg + ".flash_fwd")
    spark = importlib.import_module(pkg + ".flash_fwd_sm120")
    vendor = importlib.import_module(pkg + ".pack_gqa")
    dao = importlib.import_module("flash_attn.cute.pack_gqa")
    original = Path(vendor.__file__)
    full = Path(dao.__file__)
    require(p.sha(original) == ORIGINAL and p.sha(full) == UPSTREAM, "PackGQA changed")
    require(
        p.sha(Path(shared.__file__)) == SM80 and p.sha(Path(spark.__file__)) == SM120,
        "Wrong forward source",
    )
    require(
        issubclass(spark.FlashAttentionForwardSm120, shared.FlashAttentionForwardSm80)
        and shared.PackGQA is vendor.PackGQA,
        "GB10 dispatch changed",
    )
    require(
        not importlib.import_module(pkg + ".cache_utils").CUTE_DSL_CACHE_ENABLED,
        "Isolate JIT caches",
    )
    with ExitStack() as cleanup:
        if arm == "ported":
            path = (
                Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
                / "pack_gqa.py"
            )
            port(original, full, path)
            name = pkg + "._gb10_test_pack_gqa"
            require(name not in sys.modules, "Previously loaded port")
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            cleanup.callback(sys.modules.pop, name)
            spec.loader.exec_module(module)
            cleanup.enter_context(patch.object(shared, "PackGQA", module.PackGQA))
            require(shared.PackGQA is not vendor.PackGQA, "Port never installed")
        yield interface
    require(
        shared.PackGQA is vendor.PackGQA and p.sha(original) == ORIGINAL,
        "Worker not restored",
    )


def unpacked(interface, base_raw, base_timed):
    def wrap(name):
        if name == "hf_stock":

            def public(q, k, v, causal, lse):
                return interface.flash_attn_func(
                    q, k, v, causal=causal, pack_gqa=False, return_lse=lse
                )[:2]

            return public
        tile = tuple(map(int, name.removeprefix("tile_").split("x")))

        def fixed(q, k, v, causal, lse):
            return interface._flash_attn_fwd(
                q,
                k,
                v,
                causal=causal,
                tile_mn=tile,
                softcap=0.0,
                pack_gqa=False,
                return_lse=lse,
            )[:2]

        return fixed

    def plain(fn):
        return lambda *xs: fn(*xs, False)[0]

    raw, timed = dict(base_raw), dict(base_timed)
    for name in p.METHODS:
        if name != "dao_full":
            raw[name] = wrap(name)
            timed[name] = plain(raw[name])
    return raw, timed


def rejected(exc):
    parts = (exc, getattr(exc, "cause", None), getattr(exc, "__cause__", None))
    full = "\n".join(str(part) for part in parts if part is not None)
    if any(
        k in full.lower()
        for k in (
            "illegal memory access",
            "device-side assert",
            "unspecified launch failure",
            "out of memory",
        )
    ):
        return False
    text = re.sub(r"\x1b\[[0-9;]*m", "", full)
    text = "".join(text.split())
    return DIAG in text and "verificationfailed" in text.lower()


def probe(sweep, case, raw, _timed):
    """Check compilation on the first seed for each viable original HF call."""
    import flash_run as runner
    import torch

    args = sweep.make_reference(case, h.SEEDS[0])[0]
    row = {
        "case": case,
        "proof": [
            {
                "seed": h.SEEDS[0],
                "qkv": [runner.fingerprint(v) for v in args[:3]],
                "methods": {},
            }
        ],
    }
    for name, cfg in h.methods(case).items():
        if name == "dao_full" or cfg["bytes"] > p.BUDGET:
            continue
        try:
            raw[name](*args, True)
            torch.cuda.synchronize()
        except Exception as exc:
            if sweep.poisoned_cuda(exc) or not rejected(exc):
                raise
            code = "cute.copy predicate ((8),(1)) vs (1,(1))"
        else:
            code = "compiled"
        print("probe", case["id"], name, code, flush=True)
        row["proof"][0]["methods"][name] = code
    return row


def run(pr, folder, arm):
    import flash_run as runner

    pr = pr.resolve()
    verify_csv(pr)
    cases = h.select(pr)
    selected = partition(cases, arm)
    target = folder / (arm + ".json")
    require(
        not any(
            target.with_suffix(ext).exists()
            for ext in (".json", ".partial", ".pending")
        ),
        "Use a new output path",
    )
    require(
        os.environ.get("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED") == "0",
        "Disable persistent JIT cache",
    )
    metadata = stamp(arm)
    original_save, original_study = runner.save, runner.study

    def save(dest, data):
        data["retry"] = metadata
        if "verified" in data:
            data["verified"] = p.digest(
                {k: v for k, v in data.items() if k != "verified"}
            )
        original_save(dest, data)

    with ExitStack() as context:
        interface = None

        def study(sweep, case, raw, timed):
            nonlocal interface
            print("begin", arm, case["id"], flush=True)
            if interface is None:
                interface = context.enter_context(implementation(sweep.load_hf(), arm))
            if arm == "probe":
                return probe(sweep, case, raw, timed)
            if arm == "unpacked":
                raw, timed = unpacked(interface, raw, timed)
            return original_study(sweep, case, raw, timed)

        # Keep the original 44 indices: they determine the timing order.
        context.enter_context(h.scope(cases))
        context.enter_context(patch.object(p, "select", lambda _root: selected))
        context.enter_context(
            patch.multiple(runner, study=study, save=save, full=h.full, errors=h.errors)
        )
        context.enter_context(
            patch.object(sys, "argv", ["flash_run.py", str(pr), str(target)])
        )
        runner.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr-directory", required=True, type=Path)
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    run(args.pr_directory, args.folder, args.arm)


if __name__ == "__main__":
    main()
