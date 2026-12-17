# Signed zero in a real masked attention kernel

Two BF16 zeros can compare equal even when their bits disagree. The original Qwen4 sparse prefill kernel stopped before an unreachable future tile. The normalization could produce `-0.0`, and the masked contribution `+0.0` in PyTorch would have changed its sign. Unconditionally replacing negative zeros also changed valid results where the final tile was actually evaluated.

## Run on a CPU

From the repository root, use an environment with CPU PyTorch and `kernels[benchmark]==0.19.1`. No checkpoint, GPU, credentials or network access is needed to run the example.

```bash
ZERO_CASE=omitted HF_HUB_OFFLINE=1 kernels benchmark ./docs/verify-zero --warmup 1 --iterations 2 --json
python3 -BES docs/verify-zero/check.py --live
```

The benchmark opts into `bitwise_verification = True`. An unmodified runner ignores the attribute. On a second installation with [only the comparison patch](../benchmark-bitwise.diff) applied to the [tested development revision](https://github.com/huggingface/kernels/commit/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01), run `python3 -BES docs/verify-zero/check.py --live --fixed`. The checker invokes the real CLI for each case. A crash or an unrelated error fails the check.

| `ZERO_CASE` | Observed BF16 words | Stock | Opt-in comparison |
| --- | --- | --- | --- |
| `omitted` | `8000 8000` | False pass | Rejected |
| `blanket` | `0000 0000` | False pass | Rejected |
| `restored` | `0000 8000` | Verified | Verified |

The [CPU kernel](torch-universal/__init__.py) multiplies the smallest negative normal FP32 magnitude by a positive power of two small enough to round to negative zero. Only the first element needs a masked term.

## Run the GB10 case

Build the [attention package](../../kernels/gb10-qwen4-attention/README.md) in separate clean checkouts of `3ea1b809f5583bb6261649f02ac9edc449ad98f6` and `cf425e9aa57c8485af32a0d2726d9ddf33a28f08`. Set `OLD_BUILD` and `FIXED_BUILD` to the respective `kernels/gb10-qwen4-attention/build` directories. Use the CUDA PyTorch environment here.

```bash
python3 -BES docs/verify-zero/check.py --live --packages "$OLD_BUILD" "$FIXED_BUILD"
```

Repeat with `--fixed` on the patched CLI. The checker validates each PTX digest, copies the package into a temporary directory, and replaces only the benchmark. The [comparison](gb10.py) uses an independent full PyTorch SDPA for 2,176 tokens with a seeded mask. It checks the direction and location of every discrepancy and records tensor hashes. Verification reuses that reference, so these comparison runs supply no timing claims.

## Results

The two unmodified CLIs reported both GB10 builds as verified. In the original kernel **90 of 8,912,896** output elements were negative zeros where the reference had positive zeros. Both patched installations rejected that build and accepted the corrected one. All four installations saw identical Q, K, V, mask and reference digests. The last 128 rows of the reference contained 132,546 legitimate negative zeros. The corrected kernel preserved every one.

[Saved decisions](../../reports/qwen4-gb10/gb10-01/hf-qsa-zero.json) cover 0.19.1, the unmodified development revision, that revision with just the bitwise patch, and the [combined local patch set](../hf-patches.md). They use PyTorch 2.14.1 on CPU and GB10. Run the following checks without PyTorch or a GPU. Omit `--git` if both measured revisions are unavailable locally.

```bash
python3 -BES docs/verify-zero/check.py --git
python3 -BES docs/verify-zero/test_checks.py
```

Bitwise equality is appropriate when the benchmark explicitly promises it. Many attention implementations allow alternative evaluation orders. This prototype preserves tolerance-based checks by default. The [full-model report](../../reports/qwen4-gb10/qsa-zero.md) separates the synthetic failure from observed generation results.
