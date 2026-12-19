"""Offline Qwen4 regression for huggingface/kernels #1110 and the merged #1114."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_hf_layer as layer
import check_hf_snapshot as hub

require = hub.require
REPO = f"{hub.ORG}/{layer.NAME}"
TARGET = HERE.parent / "reports/qwen4-gb10/gb10-01/hf-fallback"
STOCK = "668d09cb75f62ddd58ee01199b2d058562ac8bd1"
UPSTREAM = "bccc5c204acb2857c29608d1b6d9219afe182446"
MERGED = "9bdc15b8d2241274351e3ee71bf079146cea993c"
REVISIONS = {
    "stock": STOCK,
    "upstream": UPSTREAM,
    "full": UPSTREAM,
    "merged": MERGED,
    "merged-full": MERGED,
}
HASHES = {
    MERGED: [
        "dd11da6ed5ac680ecea0b8b2d7eeadfb1c6df60149a9c17f9fafa08785d8e5a1",
        "127731611b36c831b193a0bbbdc5857d079d1453885a1d7c05ff552b8a852cc0",
        "2ec5a82a110d06dfa2e375ed6f5c2c2b9974775391eff883ceaf341410153dc6",
    ],
    STOCK: [
        "b3362989260fb3523c1d195eeb41982671501ec6067daefba7f756161026f902",
        "6b8c4ee2a85ea875f6d30e08c108f318d4ce9d61dab755a8324b52670c7239cf",
    ],
    UPSTREAM: [
        "5ae6028816c9fc99f0b6b935ae98e5a6916b1cca616243581fd7d04ff7c3f686",
        "00273254fa1123a5cb175a2947080e0c99218528e728040d4f0bf10c80b3f951",
    ],
}
POLICIES = ("ALL", "CANNOT_LOAD", "DEFAULT", "NONE")
FAILURES = (
    ("empty", {"version": 1}, "not available in the local cache"),
    ("missing", {"version": 2}, "Version 2 not found, available versions: 1"),
    ("branch", {"revision": "v2"}, "not in the local cache"),
    ("broken_version", {"version": 2}, "Invalid git object id"),
    ("broken_branch", {"revision": "main"}, "Invalid git object id"),
)
RUNS = ("original", "cached", "missing", "retry")
RECOVERY = RUNS + ("limited", "recovered")
MAPPED = ("cached", "retry", "recovered")
STATUS = (429, 401, 403, 404, 500, 503)
FULL = ("full", "merged-full")


def allow(revision, policy):
    return revision in (UPSTREAM, MERGED) and policy in ("ALL", "CANNOT_LOAD")


def request_tests(kernels, norms, device, policy, status):
    """Simulate a failed repository load. No HTTP request or token is needed."""
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    from huggingface_hub.errors import HfHubHTTPError

    response = httpx.Response(
        status, request=httpx.Request("GET", "https://example.invalid/")
    )
    failure = HfHubHTTPError("mocked repository load", response=response)
    with patch.object(kernels.LayerRepository, "load", side_effect=failure) as blocked:
        try:
            replace(kernels, norms, policy, device, version=3)
        except HfHubHTTPError as exc:
            require(exc is failure, "Different error escaped")
            outcome = "raised"
        else:
            outcome = "original"
        require(blocked.call_count == 1, "Unexpected load count")
    require(
        outcome
        == ("original" if status == 429 and allow(MERGED, policy) else "raised"),
        "Unexpected HTTP fallback",
    )
    return [status, policy, outcome, blocked.call_count]


def identity(kernels, revision):
    root = Path(kernels.__file__).resolve().parent / "_internals"
    digests = [
        hashlib.sha256((root / p).read_bytes()).hexdigest()
        for p in (
            "_versions.py",
            "layer/layer.py",
            *(("hf_hub.py",) if revision == MERGED else ()),
        )
    ]
    require(
        digests == HASHES[revision],
        "Different upstream version resolver or fallback logic",
    )
    return {"commit": revision, "sha256": digests}


def replace(kernels, model, policy, device, **selector):
    repo = kernels.LayerRepository(
        REPO, layer_name=layer.LAYER, trust_remote_code=[REPO], **selector
    )
    mapping = {layer.KEY: {device: repo}}
    with kernels.use_kernel_mapping(mapping, inherit_mapping=False):
        kernels.kernelize(
            model,
            device=device,
            mode=kernels.Mode.INFERENCE,
            use_fallback=getattr(kernels.KernelizeFallback, policy),
        )


def expect(rev, case, policy):
    if case.startswith("broken"):
        return "invalid"
    if allow(rev, policy):
        return "original"
    return "missing"


def cpu(cache, revision):
    import kernels

    data = identity(kernels, revision)

    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRMSNormGated,
    )

    refs = cache / ("kernels--" + REPO.replace("/", "--")) / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(741)
    torch.set_num_threads(1)
    x, gate = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    norms = (
        torch.nn.ModuleList(
            [Qwen4MoeTextRMSNormGated(128, activation="sigmoid") for _ in range(30)]
        )
        .bfloat16()
        .eval()
    )
    original = [n.forward for n in norms]
    result = []
    with torch.inference_mode():
        expected = [n(x, gate) for n in norms]
        for key, selector, message in FAILURES:
            if revision == MERGED and key == "missing":
                message = "not available in the local cache (cached versions: 1)"
            if key == "missing":
                (refs / "v1").write_text("a" * 40)
            if key == "broken_version":
                (refs / "v2").write_text("bad-oid")
            if key == "broken_branch":
                (refs / "main").write_text("bad-oid")
            for policy in POLICIES:
                try:
                    replace(kernels, norms, policy, "cpu", **selector)
                except (ValueError, FileNotFoundError) as exc:
                    missing_file = revision == MERGED and not key.startswith("broken")
                    require(
                        isinstance(exc, FileNotFoundError) == missing_file,
                        "Unexpected offline exception type",
                    )
                    require(
                        message in str(exc),
                        f"Wrong exception for {key}: {str(exc)[:200]}",
                    )
                    outcome = "invalid" if "Invalid git" in message else "missing"
                else:
                    require([n.forward for n in norms] == original, "Override leaked")
                    for n, y in zip(norms, expected, strict=True):
                        require(
                            torch.equal(
                                n(x, gate).view(torch.int16), y.view(torch.int16)
                            ),
                            "Changed CPU values",
                        )
                    outcome = "original"
                require(
                    outcome == expect(revision, key, policy),
                    f"Unexpected {key} {policy}: {outcome}",
                )
                result.append([key, policy, outcome])
        if revision == MERGED:
            data["http"] = []
            for status in STATUS:
                for policy in POLICIES:
                    row = request_tests(kernels, norms, "cpu", policy, status)
                    data["http"].append(row)
                    require(
                        [n.forward for n in norms] == original, "Changed CPU dispatch"
                    )
                    for n, y in zip(norms, expected, strict=True):
                        require(
                            torch.equal(
                                n(x, gate).view(torch.int16), y.view(torch.int16)
                            ),
                            "Changed CPU bytes after HTTP error",
                        )
    return dict(data, cases=result, repo=REPO, layers=len(norms))


def full(root, packages, cache, card, revision=UPSTREAM):
    import kernels

    data = identity(kernels, revision)

    import record
    import torch

    record.setup()
    repo, snap, _ = hub.stage(packages, cache)[layer.NAME]
    require(
        repo == REPO and torch.cuda.get_device_name() == "NVIDIA GB10",
        "Wrong repository or device",
    )
    model = record.b.load_model(root)
    modules = model.model.language_model.layers
    norms = torch.nn.ModuleList(
        [m.linear_attn.norm for m in modules if hasattr(m, "linear_attn")]
    )
    require(len(modules) == 40 and len(norms) == 30, "Different Qwen4 architecture")
    data.update(
        repo=repo,
        build=snap.name,
        sources=layer.sources(packages),
        revision=record.b.REVISION,
        model=record.b.MODEL,
        gpu=torch.cuda.get_device_name(),
        runs={},
    )
    old = [n.forward for n in norms]
    original = layer.check(json.loads(layer.DEST.read_text()), card)
    with torch.inference_mode():
        package = kernels.get_kernel(repo, version=1, trust_remote_code=[repo])
        require(
            Path(package.__file__).resolve()
            == snap / "build" / hub.VARIANT / "__init__.py",
            "Unexpected package",
        )
        api = package.single
        require(
            api._plan(norms[0].weight.device) is not None, "GB10 preflight rejected"
        )

        def reject(*_a, **_kw):
            raise RuntimeError("Unexpected internal PyTorch reference call")

        for name in RECOVERY if revision == MERGED else RUNS:
            if name == "limited":
                data["http"] = request_tests(kernels, norms, "cuda", "CANNOT_LOAD", 429)
            elif name != "original":
                version = 2 if name == "missing" else 1
                replace(kernels, norms, "CANNOT_LOAD", "cuda", version=version)
            mapped = sum(
                n.forward.__func__ is getattr(package.layers, layer.LAYER).forward
                for n in norms
            )
            wanted = 30 if name in MAPPED else 0
            require(
                mapped == wanted and (wanted or old == [n.forward for n in norms]),
                "Wrong dispatch",
            )
            with (
                patch.object(api, "_reference", reject),
                patch.object(api, "_launch", wraps=api._launch) as launch,
            ):
                trace = layer.trace(model, list(norms), record, card, torch)
            require(
                trace == original and launch.call_count == wanted * card.LIMIT,
                "Changed full-model trace",
            )
            data["runs"][name] = {
                "trace": trace,
                "mapped": mapped,
                "launches": launch.call_count,
            }
            print(name, mapped, launch.call_count, flush=True)
    return data


def check(data, kind, card, git=False):
    require(kind in REVISIONS, "Unknown fallback scenario")
    rev = REVISIONS[kind]
    require(
        data["verified"]
        == layer.stamp({k: v for k, v in data.items() if k != "verified"}),
        "Changed measurement",
    )
    require(
        data["commit"] == rev
        and data["sha256"] == HASHES[rev]
        and data["repo"] == REPO,
        "Wrong upstream sources",
    )
    if kind == "merged":
        require(
            data["http"]
            == [
                [code, p, "original" if code == 429 and allow(rev, p) else "raised", 1]
                for code in STATUS
                for p in POLICIES
            ],
            "Wrong response or repeated load",
        )
    if kind == "merged-full":
        require(
            data["http"] == [429, "CANNOT_LOAD", "original", 1], "Wrong rate-limit case"
        )
    if kind not in FULL:
        require(
            data["layers"] == 30
            and data["cases"]
            == [
                [case, p, expect(rev, case, p)]
                for case, _, _ in FAILURES
                for p in POLICIES
            ],
            "Changed policy, count or fallback",
        )
        print(kind, len(data["cases"]), "policy cases")
        return
    ref = json.loads(layer.DEST.read_text())
    origin = layer.check(ref, card)
    require(
        all(data[k] == ref[k] for k in ("gpu", "revision", "model"))
        and re.fullmatch("[0-9a-f]{40}", data["build"]),
        "Changed platform",
    )
    require(
        set(data["sources"]) == set(layer.SOURCES)
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in data["sources"].values()),
        "Wrong sources",
    )
    if git:
        require(
            layer.sources(hub.PACKAGES, data["build"]) == data["sources"],
            "Changed sources",
        )
    steps = RECOVERY if rev == MERGED else RUNS
    require(tuple(data["runs"]) == steps, "Wrong order")
    for label, row in data["runs"].items():
        mapped = 30 if label in MAPPED else 0
        require(
            row["trace"] == origin
            and row["mapped"] == mapped
            and row["launches"] == mapped * card.LIMIT,
            "Wrong dispatch, trace or launch count",
        )
    print(kind, len(steps), "traces", origin["logits_count"], "logits each")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", choices=tuple(REVISIONS))
    p.add_argument("--model", type=Path)
    p.add_argument("--packages", type=Path, default=hub.PACKAGES)
    p.add_argument("--folder", type=Path, default=TARGET)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.packages.resolve() / "gb10-qwen4-lowbit"))
    import verify_example as card

    if a.run:
        require(
            (a.run in FULL) == bool(a.model),
            "Use a local model for the full measurement",
        )
        path = a.folder / (a.run + ".json")
        require(not path.exists(), "Use a new output path")
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve() / "cache"
            hub.offline(tmp, cache)
            if a.run in FULL:
                data = full(
                    a.model, a.packages.resolve(), cache, card, REVISIONS[a.run]
                )
            else:
                data = cpu(cache, REVISIONS[a.run])
            data["verified"] = layer.stamp(data)
            check(data, a.run, card, a.git)
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
    else:
        require(a.model is None, "Use --run full")
        for name in REVISIONS:
            check(
                json.loads((a.folder / (name + ".json")).read_text()), name, card, a.git
            )


if __name__ == "__main__":
    main()
