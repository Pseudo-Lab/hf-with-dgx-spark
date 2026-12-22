# Verify once without timing the reference

Local feature proposal for [huggingface/kernels at 8d5cd42](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b). The option below belongs to [this patch](../benchmark-clock.diff). It leaves the current behavior in place by default.

## Issue draft

**Could `kernels benchmark` verify a workload once and omit reference timing?**

When a workload supplies `verify_<name>` the CLI uses that callable for both correctness and timing. For a CUDA graph workload, a failed reference capture can cause a graph-ready candidate to run eagerly. A slow reference also dominates the cost of repeated experiments even when we only want candidate timings.

We encountered both cases on a GB10. The expert projection takes a fixed job list and can replay in a graph. The grouped reference reads sizes on the host. In a separate grouped-attention benchmark the reference captures successfully, but repeating it for every measurement takes much longer than a single correctness check.

Would an opt-in `--no-reference-timing` flag fit the benchmark CLI?

- Run the usual comparison before warmup. A mismatch must still fail. A missing reference must still leave `verified` null.
- Keep the requested timing mode for the candidate when supported. If its own graph capture fails, retain the normal eager fallback.
- Skip the reference capture, warmup, wall measurements and device measurements. Return null for every reference timing and speedup field in the existing JSONL schema. Keep the candidate samples and `--baseline` available.
- Forward the option through the Jobs command builder. No change to the tolerance, benchmark API or record schema is needed.

A small reproducer is a workload that squares an eight-element tensor and returns the same product in the verifier. Count verifier calls outside the recorded parameters. With one warmup and two iterations on CPU, the current runner makes four calls. A single verification should suffice when this option is set. To exercise the CUDA case, use a graph-compatible operation and perform a synchronous device-to-host copy inside its verifier. Also try returning the expected value plus one.

AI assistance was used to build and check the local prototype. A focused reproduction prompt is “Preserve the existing benchmark check, make the reference timer optional, keep candidate graph timing independent of the reference, and test records, wrong answers and Jobs argument forwarding.”

## CPU reproduction

The [probe](probe.py) uses the adjacent [torch-universal fixture](../verify-names/torch-universal) in a temporary directory. It runs a real CLI subprocess with Hub access disabled. Install the selected development checkout with the benchmark dependencies and a **CPU build** of PyTorch. Hiding the GPUs on a CUDA build is insufficient here because backend selection consults the installed PyTorch build.

Run these commands in the KREW repository, pointing `PATH` at the appropriate `kernels` executable. The second command needs the patch applied at the root of a separate upstream checkout.

```bash
python3 -BES docs/verify-clock/probe.py --control-only
python3 -BES docs/verify-clock/probe.py
```

| CLI case | Reference calls | Checked row | Row without verifier | Reference wall samples |
|---|---:|---|---|---:|
| Original or patched default | 4 | true | null | 2 |
| Opt in with a saved baseline | 1 | true | null | null |
| Opt in with a wrong output | 1 | exit 1 | no published file | no published file |

The CLI under test calls the verifier once for correctness and normally calls it again for warmup and each wall sample. On CPU there is no device event pass. The probe checks that stdout and the local records agree. It counts Python calls, not repeated GPU work inside a graph.

## Local runner checks

To reconstruct the four local variants use a clone with the pinned commit available and run this from the KREW tree. The [replay script](../check_hf_proposals.py) reads the seven tracked files it needs with `git show` and applies changes only in a temporary directory. It checks the full set of files in each variant, including the tests and docs.

```bash
python3 -BES docs/check_hf_proposals.py "$HF_KERNELS"
```

- `time` adds only the reference timing switch. `paired` also applies [byte comparison](../benchmark-bitwise.diff).
- `focused` adds the [workload selector](../benchmark-focus.diff) to the timing switch. See the script for the merge of adjacent arguments. `strict` also enables byte comparison for opted-in workloads.
- Use an isolated development install at the pinned revision. Verify `kernels.__file__` and `kernels.__version__` together. A Python source directory without local distribution metadata can accidentally report the version of a different installed wheel.
- From the upstream `kernels` package directory run `python -m pytest -q tests/test_cli_benchmark{,_jobs,_hub}.py` with the benchmark and dataset dependencies. The Jobs tests are mocked.

## CUDA reproduction

The GB10 test uses the four locally built packages from [acd72d0](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/acd72d0763e994f4b75a6c64027ac908e19d1cdd/kernels). Build these from that revision and point `BUILD` at the low-bit package's `build` directory. The [workload](benchmark.py) inherits the package's staged projection and counts CLI verifier calls. The benchmark also checks the input and output in setup. These checks are deliberately outside the count. No model weights or service credentials are needed.

```bash
tmp=$(mktemp -d)
cp -r "$BUILD" "$tmp/package"
mv "$tmp/package/benchmarks/benchmark.py" "$tmp/package/benchmarks/original.py"
cp docs/verify-clock/benchmark.py "$tmp/package/benchmarks/"
for label in clock skip; do
  args=()
  if [[ "$label" == skip ]]; then args+=(--no-reference-timing); fi
  kernels benchmark "$tmp/package" --iterations 5 --warmup 1 --json \
    --output "$tmp/$label.jsonl" "${args[@]}" > "$tmp/$label.stdout"
done
```

For the separate attention run use the [eight grouped-prefill workloads](../../reports/qwen4-gb10/grouped-query.md#같은-마스크를-쓰는-한-층의-hf-벤치마크) in the attention package, five warmups and 25 iterations. Pass `--workload Qwen4GroupedPrefill.NAME` once per workload. Use `tiny_sparse`, `tiny_grouped`, `p8154_sparse`, `p8154_grouped`, `p16676_sparse`, `p16676_grouped`, `p32257_sparse` and `p32257_grouped`. Add `--no-reference-timing` to repeat the same run without the reference timer. The runner enumerates selected methods by name. The order of the four processes is `focused`, `strict`, `strict` and `focused`. Use the selector alone and then with the bitwise patch in the same order for the control. Each graph replay contains ten calls. Do not interpret a change in total CLI duration as an inference speedup.

## Evidence and scope

[Recorded run](../../reports/qwen4-gb10/gb10-01/hf-clock.json) · [Independent checks](check.py) · [Negative controls](test_checks.py)

```bash
python3 -BES docs/verify-clock/check.py --git
python3 -BES docs/verify-clock/test_checks.py
```

The checker binds the local patch, probe, workload, benchmark sources and runner fingerprints. It recalculates sample statistics, checks null fields, and rejects discrepancies in verification, capture mode, package or settings. The Jobs tests use a mock. No hosted Jobs were submitted. The separate selection and bit-comparison patches are optional controls. The timing change can be reviewed on its own.
