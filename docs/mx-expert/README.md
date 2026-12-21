# Inline scale bits for Qwen 4 experts on GB10

[CUDA Rust](device.rs) · [CPU reference](codec.py) · [measured samples](../../reports/qwen4-gb10/gb10-01/mx-expert.json) · [Korean report](../../reports/qwen4-gb10/mx-expert.md)

This research example runs a routed expert with 3 or 4 physical bits per weight, including scales. It takes BF16 inputs, converts them to E2M1 with power-of-two scales and uses native block-scaled matrix operations on GB10. For a full expert the four CUDA launches encode the input, compute the two stacked projections, apply SiLU and multiplication while encoding the result, and compute the down projection. There is no expanded weight buffer in that path.

**Scope of equality.** Both low-bit formats change the original model's values. Tests require exact agreement with the result of expanding the *same* quantized weights and activations. The example has its own layout. It does not load a standard MXFP4 checkpoint, run by default, or imply that the original BF16 answers survive quantization.

## Layout and rounding

All tensors are contiguous, little-endian and aligned to 16 bytes. The input has M rows. M is one of 64, 128, 512 and 1024 in this harness. The stacked projection has N=1024 and K=2048. The down projection has N=2048 and K=512. The native operation is `mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`. See the [PTX MMA layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) and [packed conversions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).

* Activation bytes occupy `M*K/2` and their scale array occupies `M*K/32`. Including those scales, activations take 4.25 bits per element. Each group of 32 has a biased exponent derived from the largest absolute BF16 bit pattern `p`. Use `min(156, ((p+47)>>7)-2)` and raise each exponent to at least `max(100, row_max_exponent)-3`. Round to the nearest finite E2M1 value with ties to even. Preserve the sign of zero. In the gate kernel round both the SiLU lookup and its product with the right half to BF16 before encoding.
* The activation data can be viewed as `uint32[M/16,K/64,2,8,4,2]`. The last dimension pairs the two groups of 32. Scale bytes are `uint8[M/16,K/64,16,2]`. A CTA of 128 threads handles one 2,048-column row or four 512-column rows.
* W4 uses all signed E2M1 codes. W3 has a sign and a two-bit index for magnitudes 0.5, 2, 4 and 6. Each row fits a window of three consecutive powers of two among six candidate exponents bounded by −15 and 0. Minimize the weight reconstruction error over the four possible windows and use the lower index on ties. This selection uses only checkpoint weights. Freeze the exponents before parity adjustment.
* Each group of eight weights carries one bit through the parity of the sign bits and the low bits of the magnitude indices. For the wrong parity, change the single symbol with the least increase in squared error to its nearest opposite-parity neighbor. In W4 the two zeros can carry different parity at no error cost. The CPU test compares this step to a two-state dynamic program. The guarantee is conditional on the frozen exponents.
* A weight tile covers 32 outputs by 64 input columns. For a lane `4*g+l`, the four words span output rows `8*q+g` for `q=0..3` within that tile. Bit `q` of the four-bit exponent for row `8*l+g` is the parity in word `q`. Add 112 to get the UE8M0 byte. This transpose lets each lane recover the two scale bytes used by its four MMA calls without a second weight allocation. In W3 store three words, placing the three bit planes of the fourth word in their spare nibble bits. The tensor view is `uint32[N/32,K/64,2,bits,8,4]`.
* One 64-thread block computes 64 columns and either 16 or 64 rows. The two warps use different output columns. Raw entry points assume exact grid dimensions and valid payloads. Use the private launch checks in [driver.py](driver.py). These are single-stream research kernels.

## What the bit checks establish

On a given row every activation is an integer of magnitude at most 96 times a common power of two. Every weight in an output row is an integer of magnitude at most 48 times a common power of two. For either projection **any mathematical partial sum** has integer magnitude at most `2048 × 96 × 48 = 9,437,184 < 2²⁴`. With the imposed exponent ranges all such exact sums fit in FP32.

That bound gives an independent numerical target. It cannot determine internal tensor-core rounding. The CPU reference uses binary64 matrix multiplication of the small integers and checks three complete rows per projection separately with int64. It scales once, checks all device FP32 accumulators and checks the final BF16 bits. The graph test checks the fused path against a BF16 expansion on the same inputs. The second projection consumes the first projection's output. This distinction matters when the SiLU gate magnifies early errors.

## Reproduce

From the repository root, the archived results and negative tests only need Python's standard library. The codec tests additionally need NumPy 2.

```bash
python3 -BES docs/mx-expert/check.py --git
python3 -BES docs/mx-expert/test_results.py
python3 -IB docs/mx-expert/test_codec.py
```

Use a GB10 with the recorded PyTorch and CUDA bindings, NumPy 2, safetensors and the standalone `ptxas` 13.3.33 shipped in the measured Triton installation. Set `PTXAS` to the assembler's absolute path. To check source generation separately, use `rustc 1.102.0-nightly (995a63205)`, Cargo and matching `rust-src`. The script builds offline if its toolchain dependencies are cached. The compiler initially emits the generic target. The script changes the header for the family-specific inline instructions, then compares the full PTX with the reviewed copy. Only `--write` replaces that copy.

```bash
bash docs/mx-expert/build.sh
python3 -IB docs/mx-expert/edges.py --assembler "$PTXAS"
```

The edge test needs no checkpoint. It includes all 65,280 finite BF16 input bit patterns, both signs of zero and E2M1 rounding boundaries. A finite test set cannot exhaust all input matrices. The example pins the exact compiled image used on GB10.

For a real expert replay first use the [operand collector](../check_hf_mx_operands.py) in a matching model environment. The private directory holds twelve small safetensors files. Only counts and hashes appear in the [public manifest](../../reports/qwen4-gb10/gb10-01/hf-mx-operands/3-staged.json). Set `MODEL` to the local Qwen4-35B-A3B snapshot, `OPERANDS` to the private directory and `OUTPUT` to a new JSON path. The harness checks each tensor against the manifest. `--smoke` in place of `--output` runs a single case per bit width.

```bash
ANCHOR=reports/qwen4-gb10/gb10-01/hf-mx-operands/3-staged.json
python3 -IB docs/mx-expert/replay.py --assembler "$PTXAS" \
  --root "$MODEL" --operands "$OPERANDS" --record "$ANCHOR" --output "$OUTPUT"
python3 -BES docs/mx-expert/check.py --record "$OUTPUT" --anchor "$ANCHOR"
```

## Timing boundaries

Each case is a hot replay of 1,024 rows selected from one expert. Event times exclude model loading, fitting, input capture, reference checks and graph construction. For each arm replay a graph of 12 operations in six shuffled orders and their reverses. The rotation test runs all twelve cases in a fixed sequence, with four such sequences per graph. Rotation revisits distinct buffers and makes no assertion about cache state. In every case the stored times are per graph unit in microseconds.

| Arm | Timed work |
|---|---|
| `native` | Online activation encoding, both projections and the fused SiLU gate on packed weights |
| `separate` | Same values with separate SiLU, multiply and encode kernels |
| `matched` | Same activation choices expanded directly to BF16, pre-expanded quantized weights and two PyTorch matrix multiplies |
| `two_mm` | Two matrix multiplies only, each given its own precomputed quantized BF16 input |
| `original` | Original BF16 matrix multiplies, SiLU and multiplication with no quantization |

The two-multiply control skips the dependency through the gate. The original control has a different numerical target. Matrix-only PyTorch FP4 tests use prebuilt operands, require an exactly representable scale mapping and enter the timing table only after a bitwise output match. None of these times include routing, the remaining experts or model-level generation.

The original build script had one extra line feed at the end. The verifier reconstructs that byte for the archived SHA-256 and checks new runs against the committed script. The measured JSON and PTX are unchanged.
