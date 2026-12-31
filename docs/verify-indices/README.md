# When a wrong token ID passes `kernels benchmark`

## Reproduce a false positive

A 248,320-element BF16 vector has 128 distinct scores from 1 to 128 at indices 200000 through 200127. The next score is 0.5 at index 199999. The reference and candidate call the same PyTorch operation on the same input. The candidate deliberately replaces ID 200000 with 199999 after the operation. That changes membership in the top 128, even when the order of the winners is unconstrained.

Run the commands from the repository root with `kernels[benchmark]==0.19.1` and PyTorch installed. A CPU-only build works. No checkpoint, GPU, network access or token is necessary.

```bash
INDEX_CASE=outside HF_HUB_OFFLINE=1 kernels benchmark ./docs/verify-indices --warmup 1 --iterations 2 --json
python3 -BES docs/verify-indices/check.py --live
```

The first command exits successfully and reports a verified result on the unmodified runner. The second command checks all four cases. It invokes the actual CLI, checks the workload and source digests on successful runs, and accepts a rejection only when the CLI reports the expected verification error. A CLI crash fails the check.

| Case | Deliberate change | Original | Integer check |
| --- | --- | --- | --- |
| `outside` | Substitute rank 129 for rank 128 | False pass | Rejected |
| `swap` | Exchange the positions of IDs 200000 and 200001 | False pass for an order-sensitive consumer | Rejected |
| `small` | Exchange IDs 0 and 1 in a second input | Rejected | Rejected |
| `correct` | Return PyTorch indices unchanged | Verified | Verified |

Use `--live --fixed` after installing the [local prototype](../benchmark-integer.diff) in a separate test environment. Run without flags for an offline check of the [saved CLI decisions](../../reports/qwen4-gb10/gb10-01/hf-integer.json). The [kernel](torch-universal/__init__.py) is deliberately faulty. It is separate from the [Rust proposal implementation](../../kernels/gb10-binary-draft).

## Why it happens

The [benchmark runner](https://github.com/huggingface/kernels/blob/9f1bae569e546733c50e822c883962b1c8e71ba3/kernels/src/kernels/_internals/cli/benchmark.py#L511-L520) calls [`torch.allclose`](https://docs.pytorch.org/docs/2.14/generated/torch.allclose.html) with absolute tolerance 0.01 and the default relative tolerance of 0.00001. At 200000 the allowed difference is 2.01. The actual difference of one passes. The two outputs have independent storage.

The prototype checks dtype and exact tensor equality for integer and Boolean tensors. [`torch.equal`](https://docs.pytorch.org/docs/2.14/generated/torch.equal.html) alone does not check dtype. Floating-point and complex outputs keep the existing comparison. [`torch.topk`](https://docs.pytorch.org/docs/2.14/generated/torch.topk.html) does not specify a universal order for tied indices. The membership example has a unique cutoff. An order-insensitive workload can normalize its order before comparison.

## Question for maintainers

Would exact integer and Boolean output checks be appropriate by default for `kernels benchmark`? The smallest regression uses two INT64 values in independent tensors. It needs neither CUDA nor Qwen weights. An alternative is to let a workload request an exact comparison.

Codex helped reproduce this issue, develop the local prototype and run regression tests. A concise reproduction prompt is “Check if a one-unit error in a large token index can pass the default CLI verification. Test a candidate outside the top 128 and keep the floating-point comparison unchanged.” This is a draft for human review.
