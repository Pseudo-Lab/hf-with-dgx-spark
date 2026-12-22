# Reproduce a false pass in `kernels benchmark`

See the [compatibility and cost checks](compat/README.md) before using the initial patch. The [two follow-up designs and their controls](choices/README.md) show where an address-based check still fails. An unconditional snapshot breaks four real benchmarks that assemble their output during verification.

This small, deliberately incorrect Torch kernel writes `[1, 2]`. The reference produces `[1, 1]`. An error of one exceeds the default tolerance. The result depends on which tensor holds the reference.

Use PyTorch with a working backend and `kernels[benchmark]==0.19.1`. A CPU-only PyTorch wheel works. From the root of this repository run each command separately. The directory is a self-contained local kernel. No model, kernel builder, external checkout, API token or Hub upload is needed.

```bash
export HF_HUB_OFFLINE=1
DEMO_CASE=shared kernels benchmark ./docs/verify-buffer --iterations 2 --warmup 1 --json
DEMO_CASE=independent kernels benchmark ./docs/verify-buffer --iterations 2 --warmup 1 --json
DEMO_CASE=correct kernels benchmark ./docs/verify-buffer --iterations 2 --warmup 1 --json
```

| Case | Kernel output | Reference storage | 0.19.1 | With [the proposed fix](../benchmark-snapshot.diff) |
| --- | --- | --- | --- | --- |
| `shared` | `[1, 2]` | Fills the output | Pass (incorrect) | Fail |
| `independent` | `[1, 2]` | New tensor | Fail | Fail |
| `correct` | `[1, 1]` | Fills the output | Pass | Pass |

Run `python3 -BES docs/verify-buffer/check.py` to check the three commands with the installed `kernels` executable. Use `--fixed` with a patched executable. The script checks the exit status and verification result, plus the kernel ID and benchmark SHA-256 for each successful invocation.

A pass returns exit code 0 with `"verified": true`. A mismatch should return 1 with `Verification failed for rows`. The default case is `shared`. The reported run times are irrelevant to this correctness check.

See the [benchmark](benchmarks/benchmark.py), [two-element kernel](torch-universal/__init__.py) and [root cause and regression tests](../hf-benchmark-output.md).
