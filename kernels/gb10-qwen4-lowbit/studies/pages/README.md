# Synthetic file reads on a GB10

This diagnostic does not load a checkpoint or accept a path to a data file.
It creates one unnamed ext4 file of generated integers in the scratch
directory. The GPU writes only to separate CUDA allocations. Only aggregate
counts and a bounded list of synthetic segment offsets leave the process.

The default path copies bytes from the CPU to a pinned host buffer, then
to device memory in 64 MiB steps. Use `--probe-private` **only for this
diagnostic**. It enables GPU reads of the private test mapping, a path
that has yielded wrong values in earlier model experiments. Do not use
direct GPU reads of a checkpoint in the model loader.

Use the [Rust toolchain](../../CUDA-RUST.md) for SM 12.1 and the matched
Python environment with PyTorch, NumPy and CUDA Python bindings. From the
kernel directory, pick a new scratch directory on an ext4 volume.

```bash
src="$PWD/studies/pages"
scratch="$(mktemp -d "$PWD/.page-test.XXXXXXXX")"
cd "$scratch"
bash "$src/build.sh"
python -B "$src/measure.py" --mib 64 --rounds 1 --probe-private
```

Use a second empty directory for the full run. Rebuild there or copy the
verified `pages.ptx`. The harness checks the compiled PTX digest before JIT.
It refuses to replace a prior `pages.jsonl`.

```bash
python -B "$src/measure.py" --mib 2048 --rounds 16 --probe-private
```

Every 32-bit word is a permutation of its index. First we corrupt 65 words
of the staging buffer and require the GPU to find exactly those changes,
including the 64 that match a different 256-byte segment. The next copy
restores the clean data. Each subsequent trial takes a fresh private
mapping of the same scratch file. It reads all words twice on the GPU,
then checks the CPU SHA-256. No global cache flush, privileged operation,
access-bit reset or driver change is needed. A read hint targets only the
new file, before the first CPU hash check.

| Arm | Before the GPU comparison |
|---|---|
| S | CPU copy through pinned and device scratch |
| P | Populate CPU page tables with MADV_POPULATE_READ |
| T | Populate and read one byte per 4 KiB page plus the last byte on CPU |
| F | Fresh mapping without a page hint or touch |

The order rotates. Each group of four rotations reverses direction.
Counters give the number of wrong 32-bit words, how many match the
same offset on the first 4 KiB page of their 64 KiB interval, affected
256-byte pieces, full pieces and affected pages. Offsets identify the
first 32 affected pieces. Zeros in a finite test do not establish hardware
correctness. An unexpected read does not identify the failing layer of the
memory stack. This is a diagnostic, not a throughput comparison.
