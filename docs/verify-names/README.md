# Reproduce a missing workload in `kernels benchmark`

Two people can add separate benchmark files with the same class and method names. On [v0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f) and [4bba8ae](https://github.com/huggingface/kernels/tree/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01), the CLI runs both workloads, returns success and reports only the second timing. The verification status also comes from the second file.

## CPU reproduction

Use the installed `kernels[benchmark]` CLI and a working PyTorch environment. From the KREW repository root, run the following commands. The two scripts use a local, backend-independent kernel. They need no compiler, GPU, model weights, access token or Hub write.

```bash
export HF_HUB_OFFLINE=1
kernels benchmark ./docs/verify-names --iterations 2 --warmup 1 --json
python3 -BES docs/verify-names/check.py
```

File [A](benchmarks/benchmark_a.py) benchmarks a one-element square with no reference. File [B](benchmarks/benchmark_b.py) squares two elements and checks the result against multiplication. Both classes expose `Panel.benchmark_rows`. The checker runs the CLI six times in fresh local directories. The release prints a single report and the development CLI prints one JSON record per result.

| Scripts in filename order | Original CLI on both versions | With the [isolated fix](../benchmark-names.diff) |
|---|---|---|
| A alone | One unverified result | Same |
| B alone | One verified result | Same |
| A then B | Only B, verified | Exit 1 and no JSON |
| B then A | Only A, unverified | Exit 1 and no JSON |
| B becomes `Gate` | Both results | Both results |
| B uses `benchmark_step` and `verify_step` | Both results | Both results |

The two computations are correct. What disappears is the first record, including whether its output was checked. The CLI can still fail immediately if a reference rejects an output. This example concerns workloads that finish successfully.

## Local fix and regression coverage

The [runner](https://github.com/huggingface/kernels/blob/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01/kernels/src/kernels/_internals/cli/benchmark.py#L798-L816) merges each script's results into a dictionary keyed by `ClassName.workload`. The [proposed change](../benchmark-names.diff) rejects keys already present before merging the next script. The error names the later script and lists the duplicate keys in sorted order. Unique keys keep their original spelling and reporting format. The patch only covers collisions across scripts.

Install the locally patched runner in a separate environment, then check it with `python3 -BES docs/verify-names/check.py --fixed`. This requires an actual duplicate diagnostic, exit 1 and empty stdout. A missing dependency or an unrelated crash fails the test.

On AArch64 Linux with PyTorch 2.14.1+cpu, both versions produced the six results above with and without the patch. This gives 24 invocations and four rejected collisions. The added upstream test failed on both originals because the CLI returned normally. With the patch, the selected CLI tests passed on 0.19.1 (5 passed) and the development revision (38 passed, 5 skipped). No GPU results are inferred from this check.

## Check the four KREW packages

[Recorded workloads and outcomes](../../reports/qwen4-gb10/gb10-01/hf-workloads.json) · [Issue draft](issue.md)

The two runners and their patched counterparts discovered the same 179 names at [f6e661e](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/f6e661e7dd3f8f2afa8e02e87b6d762b4b32388c/kernels). Each package had one benchmark script. The four packages exposed 22 draft, 36 attention, 119 low-bit and 2 normalization workloads. All had callable reference methods. Discovery alone does not test their numerical accuracy.

```bash
# Check the saved evidence with the Python standard library.
python3 -BES docs/verify-names/audit.py --git
python3 -BES docs/verify-names/test_checks.py

# Inspect the checked-out benchmark classes through the installed runner.
# This imports the four trusted scripts and does not launch their workloads.
python -B docs/verify-names/inventory.py
```

The [regression tests](test_checks.py) reject reversed results, wrong script hashes, partial output, an unrelated diagnostic and a missing script execution. The inventory checker works within each package. Names may be reused in separate packages.
