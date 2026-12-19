# When 939 incorrect BF16 words pass a numerical tolerance

[Benchmark](gb10.py) · [Recorded decisions](../../reports/qwen4-gb10/gb10-01/hf-underflow.json) · [Verifier](../check_hf_underflow.py) · [Proposed opt-in check](../benchmark-bitwise.diff)

The original GB10 gate kernel rounded a product separately on a particular driver. With four nonzero terms per dot product, a difference of one FP32 subnormal unit can cross the boundary between BF16 zero and its smallest nonzero value. This is an example where a numerical tolerance is useful for one task and insufficient for a bit-exact contract. The benchmark never flips a result bit. It calls the two real projection kernels on constructed inputs. It does not claim a failure rate for natural prompts.

The first row is projected separately and then as part of a 16-row control. The two output widths are 1,152 and 1,664. The single-row calls differ at 384 and 555 positions on NVIDIA GB10 with CUDA 13.0 and PyTorch 2.14.1+cu130. The 16-row controls match for this driver. Together the calls return 17 × 2,816 = 47,872 BF16 words. The tuned kernel matches throughout. Other compilers can give different results on the original code. The [compiler comparison](../../reports/qwen4-gb10/gate-round.md) covers this separately.

| CLI | Original, flag off | Original, flag on | Tuned, flag off | Tuned, flag on |
|---|---|---|---|---|
| kernels 0.19.1 | pass | pass | pass | pass |
| [8d5cd42](https://github.com/huggingface/kernels/commit/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b) | pass | pass | pass | pass |
| Same revision with just the proposed patch | pass | fail | pass | pass |

`KREW_CHECK_BITS` sets a benchmark class attribute. Only the local patch reads that attribute. Numerical verification stays the default. The single intended failure exits with status 1 and `Verification failed for projection`. These decisions are the measured outcome. No speed result is inferred from the two iterations.

## Audit on CPU

From the repository root, with both historical revisions available, run

```bash
python3 -BES docs/check_hf_underflow.py --git
python3 -BES docs/test_hf_underflow.py
```

The offline check reconstructs each input from its integer BF16 representation. It independently computes the expected row and the original separate-rounding row using integer multiples of half a minimum FP32 subnormal. It checks their SHA-256 digests, the PTX from each revision, benchmark and patch hashes, the measured error counts, CLI decisions and controls. The CLI reference itself uses per-row PyTorch linear projections during setup.

## Repeat on GB10

Use clean source trees for [original](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/680a82b5a74a7e582b3455b1c8acc187807ec22e) and [tuned](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3842848e23d644a044fa76faa3f29163ac6d7d42). In each tree, follow [the build instructions](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md) at that revision to build `kernels/gb10-qwen4-lowbit`. Keep the two builds separate so their Git metadata is intact. Set `ORIGINAL` and `TUNED` to the source roots, `REPO` to the current checkout and `RUN` to a fresh directory. Use absolute paths.

Run the following block once in each of three environments with `CASE` set to `stable`, `stock` or `single`, respectively. Use the PyPI wheel, an unmodified source install from 8d5cd42, and a separate source install of that same revision with `git apply "$REPO/docs/benchmark-bitwise.diff"`. Use the same compiled Python extension for the two source installs. Check that `python` and `kernels` select the intended environment.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
dir="$RUN/$CASE"
mkdir -p "$dir"
src=$(python -c 'import kernels,pathlib; print(pathlib.Path(kernels.__file__).parent / "_internals")')
sha256sum "$src"/{benchmark.py,cli/benchmark.py} | cut -d' ' -f1 > "$dir/runner"
for name in original tuned; do
    tree="$ORIGINAL"
    if [[ "$name" == tuned ]]; then tree="$TUNED"; fi
    for bit in 0 1; do
        dest="$dir/$name/$bit"
        mkdir -p "$dest"
        cp -r "$tree/kernels/gb10-qwen4-lowbit/build" "$dest/package"
        cp "$REPO/docs/underflow/gb10.py" "$dest/package/benchmarks/benchmark.py"
        export HF_HOME="$dest/cache" KERNELS_CACHE="$dest/kernels" KREW_CHECK_BITS="$bit"
        rc=0
        (cd "$dest" && kernels benchmark ./package --warmup 1 --iterations 2 --json >out 2>log) || rc=$?
        echo "$rc" > "$dest/rc"
    done
done
```

After all three environments, run

```bash
python3 -BES "$REPO/docs/check_hf_underflow.py" --capture "$RUN" --output "$RUN/replay.json" --git
cmp "$RUN/replay.json" "$REPO/reports/qwen4-gb10/gb10-01/hf-underflow.json"
```

The replay pins the software and expected raw results. Keep results for other toolchains separate. This is local evidence for a possible upstream discussion. No change to the default CLI is needed to reproduce the first two rows.
