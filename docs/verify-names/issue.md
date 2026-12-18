# Two benchmark files can silently share one result

## Steps to reproduce

Run the [offline example](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/5a2c9e4e7a950bb614e18b72a9ec55b81cd45ec7/docs/verify-names) with a CPU PyTorch environment and `kernels[benchmark]`.

```bash
HF_HUB_OFFLINE=1 kernels benchmark ./docs/verify-names --iterations 2 --warmup 1 --json
```

Two files declare `Panel.benchmark_rows`. The first squares one element without a reference. The second squares two and provides a reference. Both files run successfully. Reverse their filenames and run again, or use `python3 -BES docs/verify-names/check.py` to run both orders and four controls.

## Actual behavior

The CLI exits successfully with one result. In the original order `Panel.rows` is verified. After exchanging the filenames it is unverified. Running each script individually produces its own result. Changing either class or workload name preserves both records.

## Expected behavior

Both results should remain visible or the CLI should report a duplicate before emitting a partial report. The [merge in the runner](https://github.com/huggingface/kernels/blob/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01/kernels/src/kernels/_internals/cli/benchmark.py#L798-L816) currently updates a dictionary keyed by class and workload, without checking for an existing key.

Would a diagnostic listing the later file and duplicate keys be useful? This would preserve the existing result schema and identifiers for runs with unique names. A small local patch rejected collisions in both orders on the two versions below, and both rename controls retained their results.

## Environment

- `kernels` v0.19.1 and development revision `4bba8ae1dcd4aa65b15bd0e154690f50476e1b01`
- AArch64 Linux and PyTorch 2.14.1+cpu
- Local scripts, no model or Hub writes

AI assistance was used for the investigation and regression tests. A focused reproduction prompt is “Run two local Hugging Face Kernels benchmark scripts with identical class and workload names and distinct verification status. Swap the filenames. Check standalone and renamed controls, then test a diagnostic that preserves unique names.”
