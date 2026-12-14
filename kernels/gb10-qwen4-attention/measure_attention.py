"""Test the built kernel on GQA and real, independently cached Qwen4 blocks."""

import argparse
import json
import statistics
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

from activation_study import survey
from experiment import MODEL, REVISION, differences, environment, kernel, save, setup


def samples(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def packed(q, k, v, mask):
    return torch.nn.functional.scaled_dot_product_attention(
        q.reshape(q.size(0), 2, 8, 256), k, v, mask
    ).reshape_as(q)


def stress(api):
    lengths = (
        1,
        2,
        7,
        8,
        15,
        16,
        31,
        32,
        49,
        63,
        64,
        127,
        128,
        129,
        254,
        256,
        257,
        383,
        384,
        385,
        513,
        847,
        1024,
        2047,
        2048,
        2049,
        2051,
        2177,
        2213,
        4093,
        4096,
        5119,
        5120,
        5121,
        5250,
        6144,
        8191,
        8192,
        16384,
        32768,
        65536,
        65537,
        131072,
        262144,
        524288,
        1048575,
        1048576,
    )
    report = []
    for n in lengths:
        if n <= 1024:
            repeats = 900
        elif n <= 8192:
            repeats = 300
        elif n <= 65536:
            repeats = 65
        else:
            repeats = 16
        counts = torch.zeros(repeats, device="cuda", dtype=torch.int64)
        for i in range(repeats):
            q = samples(1, 16, 1, 256)
            k, v = samples(1, 2, n, 256), samples(1, 2, n, 256)
            scale = (
                0.01,
                0.5,
                1.0,
                1.5,
                4.0,
                6.0,
                8.0,
                14.0,
                100.0,
                1.0,
                9.0,
                1.0,
                3.0,
                2.0,
                0.1,
            )[i % 15]
            q.mul_(scale)
            k.mul_(scale)
            v.mul_(
                (0.01, 1e-36, 1e36, 0.1, 1.0, 5.0, 1e-39, 100.0, 1.0, 1.0e-10, 1e16)[
                    i % 11
                ]
            )
            drop = (
                0.15,
                0.98,
                0.99,
                0.8,
                0.0,
                1.0,
                0.22,
                0.1,
                0.07,
                0.0,
                0.2,
                0.5,
                0.9,
            )[i % 13]
            mask = torch.rand(1, 1, 1, n, device="cuda") > max(drop, (n - 2048) / n)
            if i % 32 == 1:
                mask[..., : n // 2] = False
            if not api.sdpa.eligible(q, k, v, mask):
                raise RuntimeError("GQA fallback during stress test")
            counts[i] = differences(
                packed(q, k, v, mask), kernel().decode_attention(q, k, v, mask)
            )
        row = {
            "keys": n,
            "cases": repeats,
            "bf16_elements": 4096 * repeats,
            "different_elements": counts.sum().item(),
            "failed_cases": counts.nonzero().flatten().tolist(),
        }
        report.append(row)
        if row["different_elements"]:
            raise RuntimeError(row)
    return report


def paired(reference, candidate, loops, scope=nullcontext, *, before=nullcontext):
    # Compare wall time, including allocations and Python dispatch, with
    # synchronization at batch boundaries. All trials use warmed kernels.
    times = []
    for fn, ctx in ((reference, before), (candidate, scope)):
        with ctx():
            for _ in range(4):
                fn()
    for i in range(12):
        order = ["baseline", "candidate"]
        if i % 2:
            order.reverse()
        row = {"order": order}
        for label in order:
            fn, ctx = (reference, before) if label == "baseline" else (candidate, scope)
            with ctx():
                torch.cuda.synchronize()
                start = perf_counter_ns()
                for _ in range(loops):
                    fn()
                torch.cuda.synchronize()
                row[label] = (perf_counter_ns() - start) / (loops * 1000)
        times.append(row)
    return {
        "calls_per_batch": loops,
        "baseline_us": statistics.median(a["baseline"] for a in times),
        "candidate_us": statistics.median(a["candidate"] for a in times),
        "paired_speedup": statistics.median(
            a["baseline"] / a["candidate"] for a in times
        ),
        "batches_us": times,
    }


def attention_timings():
    results = []
    fn = kernel().decode_attention
    for n in (
        49,
        847,
        2048,
        4096,
        5120,
        5121,
        8192,
        32768,
        65536,
        131072,
        262144,
        1048576,
    ):
        q = samples(1, 16, 1, 256)
        k, v = samples(1, 2, n, 256), samples(1, 2, n, 256)
        mask = (
            torch.arange(n, device=q.device) % max(1, (n + 2047) // 2048) == 0
        ).view(1, 1, 1, n)
        if not kernel().integration.sdpa.eligible(q, k, v, mask):
            raise RuntimeError(n)
        row = paired(
            partial(packed, q, k, v, mask),
            partial(fn, q, k, v, mask),
            max(2 if n > 65536 else 6, min(100, 120000 // n)),
        )
        results.append({"keys": n, **row})
        print("GQA", n, round(row["paired_speedup"], 3), flush=True)
    return results


def batched_attention(api):
    """Test each supported grid and the conservative eight-row cutoff."""
    stress = []
    times = []
    for batch in (2, 3, 4, 8):
        limit = 1024 if batch == 8 else (1 << 20) // batch
        if not api.sdpa.qualified("sdpa", torch.device("cuda", 0), batch):
            raise RuntimeError(f"Batch {batch} failed qualification")
        lengths = {1, 2, 127, 128, 129, 847, 1024, 1025, 2048, 4096, 8192, limit}
        if batch != 8:
            split = min(5120, 10240 // batch)
            lengths.update((split, split + 1, 5120, 5121, 16384, 16385, 32768))
        for n in sorted(lengths):
            fast = n <= limit
            repeats = 64 if n <= 4096 else 12 if n <= 32768 else 3
            counts = torch.zeros(repeats, device="cuda", dtype=torch.int64)
            for i in range(repeats):
                q = samples(batch, 16, 1, 256)
                k, v = samples(batch, 2, n, 256), samples(batch, 2, n, 256)
                q.mul_((0.01, 1.0, 10.0, 0.5, 3.0)[i % 5])
                k.mul_((1.0, 4.0, 8.0, 1.0)[i % 4])
                v.mul_((1.0, 1.0e-37, 1.0e35)[i % 3])
                mask = torch.rand(batch, 1, 1, n, device=q.device) > max(
                    0.2, (n - 2048) / n
                )
                if i % 2 == 1:
                    mask[0].zero_()
                    mask[-1, ..., : n // 2] = False
                args = (q, k, v, mask)
                if api.sdpa.eligible(*args) != fast:
                    raise RuntimeError(f"Unexpected SDPA path {batch=} {n=}")
                expected = packed(*args)
                # For rejected lengths test the experimental kernel directly.
                # Do not count fallback-vs-itself as kernel validation.
                actual = (
                    kernel().decode_attention(*args)
                    if fast
                    else api.sdpa._decode(*args).transpose(1, 2)
                )
                counts[i] = differences(expected, actual)
            row = {
                "batch": batch,
                "keys": n,
                "enabled": fast,
                "cases": repeats,
                "bf16_elements": 4096 * batch * repeats,
                "different_elements": counts.sum().item(),
                "failed_cases": counts.nonzero().flatten().tolist(),
            }
            if row["different_elements"]:
                raise RuntimeError(row)
            stress.append(row)
        for n in (49, 847, 1024, 2048, 4096, 8192):
            q = samples(batch, 16, 1, 256)
            k, v = samples(batch, 2, n, 256), samples(batch, 2, n, 256)
            mask = torch.rand(batch, 1, 1, n, device=q.device) > max(
                0.2, (n - 2048) / n
            )
            args = (q, k, v, mask)
            enabled = n <= limit
            timer = paired(
                partial(packed, *args),
                partial(
                    kernel().decode_attention if enabled else api.sdpa._decode, *args
                ),
                max(8, min(100, 350000 // (batch * n))),
            )
            times.append({"batch": batch, "keys": n, "enabled": enabled, **timer})
            print(
                "GQA", batch, n, enabled, round(timer["paired_speedup"], 3), flush=True
            )
    return stress, times


def rejected_flash():
    # A dense causal mask permits the same tokens in both calls. Isolate
    # backend arithmetic from sparse selection or changing the KV cache.
    rows = []
    for n in (49, 847):
        for tokens in (1, n):
            q = samples(1, 16, tokens, 256) * 0.03
            k, v = samples(1, 2, n, 256) * 0.03, samples(1, 2, n, 256) * 0.03
            mask = (
                torch.arange(n, device=q.device)
                <= torch.arange(n - tokens, n, device=q.device)[:, None]
            )[None, None]
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                if tokens == 1:
                    y = packed(q, k, v, mask)
                else:
                    y = torch.nn.functional.scaled_dot_product_attention(
                        q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), mask
                    )
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                other = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True, is_causal=tokens > 1
                )
            rows.append(
                {
                    "tokens": tokens,
                    "keys": n,
                    "elements": y.numel(),
                    "different_elements": differences(y, other).item(),
                }
            )
    return rows


def expert_control(api):
    """Show why replacing a grouped prefill GEMM with decode MMAs is unsafe."""
    rows = []
    device = torch.device("cuda")
    ids = torch.zeros(8, dtype=torch.int64, device=device)
    for msize, k in ((1024, 2048), (2048, 512)):
        weight = samples(1, msize, k)
        x = samples(64, k)
        if k == 2048:
            direct = torch.stack(
                [api.experts._project(row[None], weight, ids)[0] for row in x]
            )
        else:
            direct = torch.cat(
                [api.experts._project(chunk, weight, ids) for chunk in x.split(8)]
            )
        for n in (1, 2, 8, 16, 17, 31, 32, 48, 64):
            expected = x[:n] @ weight[0].T
            rows.append(
                {
                    "rows": n,
                    "channels": k,
                    "elements": expected.numel(),
                    "different_elements": differences(expected, direct[:n]).item(),
                }
            )
    return rows


def checkpoint():
    return Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            allow_patterns=[
                "*.safetensors",
                "model.safetensors.index.json",
                "config.json",
            ],
        )
    )


def blocks():
    root = checkpoint()
    cfg = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    cfg._attn_implementation = "sdpa"
    weights = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(cls, index, name, **kwargs):
        with torch.device("meta"):
            layer = cls(cfg, **kwargs)
        values = {}
        for field in layer.state_dict():
            key = f"model.language_model.layers.{index}.{name}.{field}"
            with safe_open(root / weights[key], framework="pt", device="cpu") as f:
                values[field] = f.get_tensor(key).clone().cuda()
        layer.load_state_dict(values, assign=True)
        return layer.eval()

    layers = torch.nn.ModuleList(
        [
            load(m.Qwen4MoeTextGatedDeltaNet, 0, "linear_attn", layer_idx=0),
            load(m.Qwen4MoeTextAttention, 3, "self_attn", layer_idx=3),
            load(m.Qwen4MoeTextGatedResidual, 0, "attn_hyper_connection"),
        ]
    ).eval()
    return cfg, layers


def run_blocks(layers, cache, x, angles, mask):
    linear, full, mix = layers
    mixed, _, inject = mix(x.repeat(1, 1, 4))
    delta = linear(x, cache=cache)
    attn = full(x, angles, mask, cache)[0]
    layer = cache.layers[3]
    return {
        "mix": mixed,
        "inject": inject,
        "delta": delta,
        "attention": attn,
        "conv": cache.get_conv_state(0),
        "recurrent": cache.get_recurrent_state(0),
        "key": layer.keys,
        "value": layer.values,
        "compressed": layer.compressed_states["indexer"],
        "tail": cache.get_compression_tail(3),
    }


def block_validation(cfg, layers, *, batched=False):
    rows = []
    if batched:
        lengths = (
            1,
            2,
            3,
            4,
            5,
            16,
            49,
            64,
            65,
            257,
            847,
            1023,
            2047,
            2049,
            2561,
            3414,
            5121,
        )
        cases = [(b, n, True) for b in (2, 3, 4, 8) for n in lengths if b * n <= 10400]
    else:
        lengths = (1, 2, 3, 4, 7, 16, 49, 64, 65, 257, 847, 2049, 2052)
        cases = [(1, n, pad) for n in lengths for pad in (False, True)]
    for b, n, pad in cases:
        old, fast = DynamicCache(config=cfg), DynamicCache(config=cfg)
        counts = Counter()
        mask = torch.zeros((b, 1), dtype=torch.int64, device="cuda")
        for i, length in enumerate((n, 1, 1, 1, 1, 1, 5)):
            x = samples(b, length, 2048) * 0.03
            angle_rows = 1 if n % 2 else b
            angles = (
                samples(angle_rows, length, 64) * 0.03,
                samples(angle_rows, length, 64) * 0.03,
            )
            if batched:
                # One complete row and one entirely masked prompt, followed
                # by live appends. Other rows exercise non-contiguous masks.
                inc = torch.randint(0, 2, (b, length), device="cuda")
                inc[0, :] = 1
                inc[-1, :] = int(i != 0)
            else:
                inc = torch.ones((b, length), device="cuda", dtype=torch.int64)
                if pad and length > 1:
                    inc[:, : max(1, length // 5)] = 0
            mask = torch.cat((mask, mask[:, -1:] + inc.cumsum(-1)), dim=1)
            ref = run_blocks(layers, old, x, angles, mask)
            with kernel().optimize(layers):
                got = run_blocks(layers, fast, x, angles, mask)
            for key, value in ref.items():
                diff = differences(value, got[key]).item()
                if diff:
                    raise RuntimeError((b, n, pad, length, key, diff))
                counts[key] += value.numel()
        rows.append(
            {
                "batch": b,
                "prefill": n,
                "padding": pad,
                "steps": 7,
                "elements": counts,
                "different_elements": 0,
            }
        )
    return rows


def block_timings(layers):
    linear, full, mix = layers
    rows = []
    for n in (49, 847, 2049):
        x = samples(1, n, 2048) * 0.03
        angles = samples(1, n, 64) * 0.03, samples(1, n, 64) * 0.03
        mask = torch.arange(n + 1, device=x.device)[None, :]
        for name, layer, args in (
            ("linear", linear, (x,)),
            ("qsa", full, (x, angles, mask)),
            ("mix", mix, (x.repeat(1, 1, 4),)),
        ):

            def call(layer=layer, args=args):
                return layer(*args)

            def scope(layer=layer):
                return kernel().optimize(layer)

            row = paired(call, call, 10 if n < 2049 else 4, scope)
            rows.append({"tokens": n, "block": name, **row})
            print("block", n, name, round(row["paired_speedup"], 3), flush=True)
    return rows


def shared_attention(api):
    """Use exactly the Transformers reference layout, including repeat_kv."""
    from transformers.integrations.sdpa_attention import repeat_kv

    result = []
    for t, n in (
        (3, 2052),
        (4, 1803),
        (5, 847),
        (8, 32768),
        (49, 2049),
        (64, 8192),
        (847, 847),
        (2048, 2048),
        (8192, 8192),
    ):
        q = samples(1, 16, t, 256)
        k = samples(1, 2, n, 256)
        v = samples(1, n, 2, 256).transpose(1, 2) if t == n else samples(1, 2, n, 256)
        mask = torch.rand((1, 1, t, n), device="cuda") > 0.3
        mask[..., 0, :] = False
        args = (q, k, v, mask)
        enabled = api.sdpa.can_share(*args)

        def reference(q=q, k=k, v=v, mask=mask):
            return (
                torch.nn.functional.scaled_dot_product_attention(
                    q, repeat_kv(k, 8), repeat_kv(v, 8), mask, scale=0.0625
                )
                .transpose(1, 2)
                .contiguous()
            )

        def candidate(args=args, enabled=enabled):
            if enabled and not api.sdpa.can_share(*args):
                raise RuntimeError("Shared KV selection changed")
            return api.sdpa._shared(*args)

        expected = reference()
        bad = differences(expected, candidate()).item()
        if bad:
            raise RuntimeError((t, n, bad))
        timing = paired(reference, candidate, max(1, min(120, 800000 // (t * n))))
        result.append(
            {
                "tokens": t,
                "keys": n,
                "enabled": enabled,
                "bf16_elements": expected.numel(),
                "different_elements": bad,
                **timing,
            }
        )
        print("KV share", t, n, enabled, round(timing["paired_speedup"], 3), flush=True)
    return result


def decay_timings(api, cfg, linear):
    """On the same weights, compare the two single-pass decode paths."""

    @contextmanager
    def ordinary():
        # Keep the same optimized convolution and recurrence, but leave
        # sigmoid and the 32 decay computations in their original calls.
        with (
            patch.object(api.step.decay, "coefficients", return_value=None),
            kernel().optimize(linear),
        ):
            yield

    def fused():
        return kernel().optimize(linear)

    if not api.step.standard(linear) or api.step.decay.coefficients(linear) is None:
        raise RuntimeError("Expected verified decay lookup")
    rows = []
    for b in (1, 2, 3, 4, 8):
        first = samples(b, 49, 2048) * 0.03
        x = samples(b, 1, 2048) * 0.03

        def start(first=first):
            cache = DynamicCache(config=cfg)
            linear(first, cache=cache)
            return cache

        old, fast = start(), start()
        results = []
        for cache, scope in ((old, ordinary), (fast, fused)):
            with (
                scope(),
                patch.object(
                    api.delta, "_recurrent", wraps=api.delta._recurrent
                ) as call,
            ):
                results.append(linear(x, cache=cache))
                if call.call_count != 1 or (
                    call.call_args.kwargs.get("coefficients") is not None
                ) != (scope is fused):
                    raise RuntimeError("Decay route not exercised")
        timing = paired(
            partial(linear, x, cache=old),
            partial(linear, x, cache=fast),
            32,
            fused,
            before=ordinary,
        )
        outputs = (
            results,
            (old.get_recurrent_state(0), fast.get_recurrent_state(0)),
            (old.get_conv_state(0), fast.get_conv_state(0)),
        )
        if any(differences(*pair).item() for pair in outputs):
            raise RuntimeError("Different outputs or final state for decay lookup")
        rows.append(
            {
                "batch": b,
                "different_elements": 0,
                "elements": sum(pair[0].numel() for pair in outputs),
                **timing,
            }
        )
        print("Decay", b, round(timing["paired_speedup"], 3), flush=True)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    api = setup(out)
    result = {"environment": environment(), "stress": stress(api)}
    save(out / "operators.json", result)
    result["rejected_flash"] = rejected_flash()
    result["attention"] = attention_timings()
    result["prefill_expert_control"] = expert_control(api)
    # From-pretrained weights normally have version counters.
    with torch.inference_mode(False):
        cfg, layers = blocks()
    result["blocks"] = block_validation(cfg, layers)
    result["prefill"] = block_timings(layers)
    save(out / "operators.json", result)
    result["batch_stress"], result["batch_attention"] = batched_attention(api)
    save(out / "operators.json", result)
    result["shared_attention"] = shared_attention(api)
    result["activation"] = survey(checkpoint(), api.step.decay)
    result["decay_timings"] = decay_timings(api, cfg, layers[0])
    result["batch_blocks"] = block_validation(cfg, layers, batched=True)
    save(out / "operators.json", result)


if __name__ == "__main__":
    main()
