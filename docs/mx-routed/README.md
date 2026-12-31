# Routed W4 replay on one GB10

This directory is a research harness for the Qwen4-35B-A3B text decoder. It has no installation or Hub registration step. Read the [report](../../reports/qwen4-gb10/mx-routed.md) before interpreting the [records](../../reports/qwen4-gb10/gb10-01/mx-routed/summary.json).

## CPU verification

From the repository root, run these commands with Python 3.12. Omit `--git` for a source archive.

```bash
python3 -BES docs/mx-routed/check.py --git
python3 -BES docs/mx-routed/test_check.py
python3 -BES docs/mx-routed/test_host_cache.py
```

The checker recomputes the statistics from the archived runs and compares the source digests. The digest of a captured logit tensor covers the complete vocabulary. No logits, model weights or hidden vectors need to be downloaded for these checks. A hash cannot establish that the kernel handles untested shapes.

## How this replay works

- [cache.py](../mx-expert/cache.py) converts only routed expert weights, from the BF16 checkpoint. The [W4 codec](../mx-expert/codec.py) does not inspect prompts, activations or scores. Each of 40 private files is 384 MiB and contains the up and down matrices for 256 experts in expert order. [grouped.py](grouped.py) checks the length and SHA-256 of every file before transferring it to the current device.
- The binary launches are private to a process. Operands must be allocated by these scripts. The launchers assume exact dimensions, alignment, index bounds, stream lifetime and device. Never call them on arbitrary tensors or use the experimental patch in another request. [full.py](full.py) temporarily intercepts two internal functions. It checks the order of 40 layers during prefill and graph capture and restores the original graph upon exit.
- The harness loads the original `ring-mid` cache for the shared part of the decoder. It keeps the old expert tensors resident but replaces their computation for every text layer. The shared cache check normalizes only the order of two metadata keys. Tensor locations, sizes and all payload bytes remain part of the digest. The measured peak includes these extra allocations. Fifteen GiB is the new expert payload alone.
- [single.py](single.py) uses actual layer-zero hidden vectors and controlled expert selections. Repeating the same eight indices and sweeping all 256 indices give different reuse distances. These are synthetic routing schedules. The model passes use the real router.
- The reference path expands the same W4 values. It disables reduced-precision BF16 accumulation in that operation. The [expanded reference](expanded.py) compares the prompt, token, whole-logit and final cache records of all 450 answers against the single-token run. The tiled and vector paths produce BF16 expert outputs and retain the model's reduction order. [mtp.py](mtp.py) creates a separate proposal run only after the target graph has been replaced. It verifies each accepted prefix length on the W4 target before processing questions.

### First-token policy

[choice.py](choice.py) compares two [greedy loops](policy.py) with the same projection and target graphs. The only branch in the new policy checks whether the first generated token is one of the four IDs for A through D. If it is, run the target once before starting MTP. Stop only at the model's EOS or the ordinary limit. If more text follows, feed both shifted rows to the first draft graph, retaining the final residual of the scalar replay for row two. Every resulting token, score and cache digest must still agree with the scalar target. Candidates are never accepted without verification.

Both arms use the same sampler. Five warm inputs compare this loop with the original one. Task identity affects measurement order only. Multiple-choice requests run in two opposite orders, arithmetic requests in one order, alternating separately by language. The policy was chosen after seeing results on these same questions. This is a diagnostic on this workload. A [separate evaluation plan](plan.md) fixes a new 1,000-question split and the streamed timing endpoint before observing that experiment.

With CPU PyTorch available, run `python3 -B docs/mx-routed/test_policy.py` for synthetic continuation, EOS, rejected draft and cache-position checks. The timing and evidence checks above do not require PyTorch.

## GB10 reproduction

Use one idle GB10, the same PyTorch and CUDA environment as [the recorded run](../../reports/qwen4-gb10/gb10-01/mx-routed/smoke.json), CUDA Python bindings, PyArrow 22.0.0, the evaluation data cached by [holdout.py](../../kernels/gb10-qwen4-lowbit/holdout.py) and the NVIDIA Compute Sanitizer tools. Use the same Rust nightly, `rust-src` and `ptxas` 13.3.33 as [the expert replay](../mx-expert/README.md). The PTX build check does not change the file. The Python launcher accepts only the exact PTX and cubin hashes in [grouped.py](grouped.py).

Prepare a clean build checkout at `48fb0cd5c6d51a22899eb0e8484ef2a3b71c01ee`. Build the four kernel packages there using the [lowbit instructions](../../kernels/gb10-qwen4-lowbit/README.md). Leave the working tree clean. Use the published copy of this directory to drive those pinned packages. Use absolute paths for all the variables below.

| Variable | Meaning |
|---|---|
| `BUILD_ROOT` | Root of the pinned and built checkout |
| `MODEL` | Local `Qwen/Qwen4-35B-A3B` snapshot named `c93e56b88723044caa5fb44d752795e41f7a0cc8` with `tokenizer-compat` |
| `LOCAL_CACHE` | Private directory containing `ring-mid.safetensors` created with `--save-cache` |
| `PTXAS` | Absolute path to the measured assembler |
| `OPERANDS` | Private tensors from [the operand collector](../check_hf_mx_operands.py) |
| `BANK` | New private directory outside the model and source trees with space for 15 GiB |
| `LOGS`, `RUN` | New directories for the sanitizer logs and model results |

```bash
set -e
SRC="$PWD/docs/mx-routed"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$SRC/build.sh"
python3 -IBu docs/mx-expert/cache.py --bits 4 --root "$MODEL" --destination "$BANK" --jobs 4
bash "$SRC/sanitize.sh" "$MODEL" "$BANK" "$PTXAS" "$LOGS"
python3 -IBu "$SRC/single.py" --assembler "$PTXAS" --cache "$BANK" \
  --input "$OPERANDS" --record reports/qwen4-gb10/gb10-01/hf-mx-operands/3-staged.json \
  --result "$LOGS/single.json"
bash "$SRC/model.sh" "$BUILD_ROOT" "$MODEL" "$LOCAL_CACHE" "$BANK" "$PTXAS" "$RUN"
cp "$LOGS/single.json" "$LOGS/bounds.json" "$RUN/"
python3 -BES "$SRC/check.py" --folder "$RUN" --git --write
```

The larger sweep checks projection and scheduling boundaries. Sanitizer runs use the reduced case. See [sanitize.sh](sanitize.sh) for the filtered kernel names and flags. The harness checks for missing instrumented runs and validates the replay digests. Keep raw logs, the two weight caches, activation files and partial outputs private. Never upload a cache alongside the report.
