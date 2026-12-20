# Run just the workloads in a kernel change

**Draft for discussion with the kernels maintainers.** The local proposal adds a repeatable `--workload CLASS.NAME` to `kernels benchmark`. It keeps the existing result format. No Hub job or upstream pull request has been submitted.

## Why select workloads?

We test multiple shapes and implementations in one compiled kernel repository. A developer changing one of them needs the previous implementation, the candidate and the same reference check. Running the entire matrix during each edit makes a short precision check expensive. Copying a few classes to a temporary script changes the script hash and risks changing the fixtures.

For example, this local command compares two implementations of one signed attention projection.

```bash
kernels benchmark ./kernels/gb10-qwen4-lowbit/build \
  --workload SignedAttention.query128_interleaved \
  --workload SignedAttention.query128_quad \
  --iterations 25 --warmup 5 --json --output query.jsonl
```

Use the [local diff](benchmark-focus.diff) against [the inspected source revision](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b). It includes the method-name fix from [the suffix reproducer](verify-suffix/README.md). Apply it to a clean source tree once. The [bitwise option](benchmark-bitwise.diff) is independent and can be applied first. The KREW workloads opt into that check when available.

## Behavior and limits

- Match the exact, case-sensitive key from the results table. Strip the method prefix once. Allow suffixes such as `128rows`. Reject malformed CLI arguments before dispatch, including remote dispatch.
- Discover and import all benchmark scripts. Skip loading the kernel for a class with no selected method. Do not run an unselected setup, reference or timing method. Script imports can still execute Python.
- Repeated names select one run, in discovery order. An unknown or ambiguous selection fails before the result file is written or results are uploaded. A valid selection earlier in discovery can already have run. With no selection the full suite runs.
- Compare against the same subset of the baseline. An unselected baseline row should not appear as a missing workload.
- Forward names as separate arguments to Jobs. This was tested with a mocked client. A remote job installs its own CLI and would need support in that version.

## Reproduce the patch tests

Use a clean copy of the pinned source and a matching locally built native extension with the project's test and benchmark dependencies. `KREW` points to this checkout. From the Hugging Face repository root, run

```bash
git apply --check "$KREW/docs/benchmark-focus.diff"
git apply "$KREW/docs/benchmark-focus.diff"
cd kernels
PYTHONPATH=src HF_HUB_OFFLINE=1 python -m pytest -q \
  tests/test_cli_benchmark.py tests/test_cli_benchmark_jobs.py tests/test_cli_benchmark_hub.py
```

The optional multi-run dataset test used `datasets==5.0.0`, `pyarrow==22.0.0` and `dill==0.4.0` on AArch64. With `datasets==5.0.1` a one-row `Dataset.from_list` failed while serializing `MonthDayNano` even without the benchmark CLI. On CPU, the selection patch passed 73 tests. The two patches together passed 75. The three CUDA-only tests in each run were excluded from those counts.

## Inspect the GB10 records

[Workload records](../reports/qwen4-gb10/gb10-01/hf-focus.json) contain only timing data and the fields used to bind each run to its code, device, input and verification status. From the KREW repository root, run

```bash
python -BES docs/check_hf_focus.py --git
python -BES docs/test_hf_focus.py
```

The offline check reuses the control parameters from the full [attention](check_hf_short_delta.py) and [low-bit](check_hf_lane_experts.py) suites. Each selected pair changes one parameter. The GPU fixtures use synthetic inputs. The report separates these graph measurements from the results of running the full model.
