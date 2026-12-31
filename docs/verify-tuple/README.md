# Check a sequence and its recurrent state together

This is a local proposal against [huggingface/kernels at 8d5cd42](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b). The [standalone patch](../benchmark-tuple.diff) uses the current tensor tolerance. A [separate variant](../benchmark-tuple-exact.diff) works on top of the [opt-in byte comparison](../benchmark-bitwise.diff). Apply one tuple patch per tree.

## Issue draft

**Would a flat tuple of tensors be useful for benchmark verification?**

A DeltaNet scan returns a BF16 sequence and the FP32 state needed to continue generation. The [benchmark interface](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/benchmark.py) exposes `self.out`. The [CLI](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L509-L521) compares one output to the verifier's return value. If a benchmark author exposes only the sequence, a wrong state is invisible to the check. Passing the two tensors as a tuple to the current comparison raises a type error.

A possible small extension would let the benchmark author expose both values with `self.out = (sequence, final_state)`. A verifier could return the matching pair. Each corresponding leaf should have the same shape, dtype and device. Its numeric comparison should follow the existing single-tensor rule. Keep one timing record and one verification status. An empty tuple, a missing leaf, or an output overwritten by the verifier must never turn a failure into a pass. No nested containers are required for this case.

To reproduce the gap on CPU, compute a sequence and a state in different dtypes. Perturb only the state. Compare the cases where the state is kept separately and where the two outputs are explicitly passed as a pair. Also let the verifier copy the expected state into the candidate buffer before returning it. A tuple snapshot taken before the verifier can protect that comparison.

AI assistance was used for the local prototype and tests. A minimal reproduction prompt is “Exercise a CLI benchmark with two tensor outputs of different dtypes, inject a state-only error or overwrite its memory from the verifier, and check status, JSONL and failure behavior with a flat tuple.”

## Scope and trade-offs

Tuple snapshots take an additional device copy of each output, outside the measured loop. This matters for long inputs. In the single-batch, 32-head example with 32,257 tokens, the sequence has 132,124,672 BF16 elements and the state has 524,288 FP32 elements. Both need to fit. The patch does not discover unreported outputs. It does not alter the single-tensor comparison or recheck every CUDA graph replay. A separate [replay check](../hf-benchmark-replay.md) addresses that problem.

## Reproduce locally

Use isolated development installations. Start from the revision above. The stock control uses no patches. For `plain` apply `benchmark-tuple.diff` alone. For `exact` first apply `benchmark-bitwise.diff` and then `benchmark-tuple-exact.diff`. The separate `focus` and `bits` regression checks start from [the workload selector](../benchmark-focus.diff) and then use these same two recipes. The [patch reconstruction test](../check_hf_proposals.py) reads seven files from Git, applies the patches in a temporary directory and checks their digests.

For the [CPU probe](probe.py), use a CPU build of PyTorch. Run each command in the corresponding environment from the KREW repository. These are offline subprocesses using the adjacent [small fixture](../verify-names/torch-universal).

```bash
python3 -BES docs/verify-tuple/probe.py stock
python3 -BES docs/verify-tuple/probe.py plain
python3 -BES docs/verify-tuple/probe.py exact
```

On GB10, set `BUILD` to the locally built attention package from [043f89d](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/043f89d1e3287999593c1d9db11ccad7896ce435/kernels/gb10-qwen4-attention). The [workload](benchmark.py) calls the package's real DeltaNet kernel on deterministic tensors. Its input, reference sequence and reference state hashes are checked against [the head-order measurements](../../reports/qwen4-gb10/gb10-01/hf-head-scan.json). Setup checks the baseline CUDA Rust output against an independent loop and the Triton implementation before fault injection.

```bash
tmp=$(mktemp -d)
cp -r "$BUILD" "$tmp/package"
mv "$tmp/package/benchmarks/benchmark.py" "$tmp/package/benchmarks/original.py"
cp docs/verify-tuple/benchmark.py "$tmp/package/benchmarks/"
cd "$tmp"
export HF_HUB_OFFLINE=1
for mode in hidden good long wrong alias missing bit; do
  rc=0
  GB10_STATE_CHECK="$mode" kernels benchmark ./package --iterations 3 --warmup 1 \
    --json --output "$mode.jsonl" > "$mode.stdout" 2> "$mode.stderr" || rc=$?
  printf '%s %d\n' "$mode" "$rc"
done
```

The stock control only requires `hidden` and `good`. Inspect the reason for every nonzero exit. An unrelated launch error is not a successful rejection.

## What the local tests found

The small CPU fixture and the GB10 scan produced the same outcomes for the five cases they share. “Hidden” intentionally withholds the state from the contract. “Rejected” means the CLI detected the verification failure. A type error does not count as a rejection.

| Case | Stock | Plain tuple | Tuple with opt-in byte comparison |
|---|---|---|---|
| Sequence only, hidden state off by one | Passed | Passed | Passed |
| Correct pair | Type error | Passed | Passed |
| State off by one | — | Rejected | Rejected |
| Verifier repairs a shared state buffer | — | Rejected | Rejected |
| Verifier omits state | — | Rejected | Rejected |
| Negative zero in the state, CPU | — | Passed | Rejected |
| Low bit flipped in one FP32 state element, GB10 | — | Passed | Rejected |
| Correct pair at 32,257 tokens, GB10 | — | Passed | Passed |

The shorter GB10 case uses 1,025 tokens. The fault injection happens after a correct scan. The long case requires approximately 254 MiB for the two snapshot tensors alone. This is a verification experiment. The injected cases should not be used to compare kernel performance.

| Patch combination | CPU tests passed | CUDA-only tests skipped on CPU | GB10 tests passed |
|---|---:|---:|---:|
| Plain | 71 | 4 | 75 |
| Exact | 74 | 4 | 78 |
| Focus and plain | 87 | 4 | 91 |
| Focus and exact | 90 | 4 | 94 |

The counts refer to the benchmark CLI, jobs and Hub test modules at the pinned commit. The four configurations share tests. Do not sum the counts to report unique coverage.

[Sanitized records](../../reports/qwen4-gb10/gb10-01/hf-tuples.json) · [Record checker](check.py) · [Negative controls](test_checks.py)

From the KREW tree, after returning from the temporary directory, run the following with a local upstream clone containing the pinned commit.

```bash
python3 -BES docs/check_hf_proposals.py "$HF_KERNELS"
python3 -BES docs/verify-tuple/check.py --git
python3 -BES docs/verify-tuple/test_checks.py
```
