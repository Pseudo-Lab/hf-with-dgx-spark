#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
commit=995a63205eff9820d50bcdd66137a222c8f67cc2
if ! grep -Fqx "commit-hash: $commit" <<<"$(rustc -Vv)"; then
    echo 'Use rustc nightly-2026-12-15 with rust-src, llvm-tools and llvm-bitcode-linker' >&2
    exit 2
fi
# LLVM resolves __nv_expf at build time. Pin the same CUDA 13.0
# bitcode used by the GB10 bit-pattern comparison.
cuda_root=${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v ptxas)")")")}
libdevice="$cuda_root/nvvm/libdevice/libdevice.10.bc"
expected=91334d6e12748f6cb5bbf0a1cd965a56bcd93dc4f496d2e5c5f8c6e523094356
if [[ ! -f "$libdevice" || "$(sha256sum < "$libdevice" | cut -d' ' -f1)" != "$expected" ]]; then
    echo "Set CUDA_HOME to CUDA 13.0 with libdevice.10.bc SHA-256 $expected" >&2
    exit 2
fi
# Preserve a possible space in the CUDA home path.
export CARGO_ENCODED_RUSTFLAGS
printf -v CARGO_ENCODED_RUSTFLAGS '%s\x1f%s\x1f%s\x1f%s' \
    -Ctarget-cpu=sm_121 -Ctarget-feature=+ptx90 -Cpanic=abort "-Clink-arg=$libdevice"
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core
file=target/nvptx64-nvidia-cuda/release/gb10_qwen4_attention.ptx
grep -q '^\.target sm_121$' "$file"
# Bound just the two-pass grouped kernel to admit three 128-thread
# blocks per SM on GB10. Keep the original compiler output intact.
tuned="$CARGO_TARGET_DIR/grouped.ptx"
awk '
    /^\.visible \.entry attend_channels\(/ { found = 1 }
    found && /^\{/ {
        print ".maxnreg 168"
        count++
        found = 0
    }
    { print }
    END { if (count != 1 || found) exit 1 }
' "$file" > "$tuned"
file="$tuned"
ptxas -v --gpu-name sm_121 "$file" -o "$CARGO_TARGET_DIR/check.cubin"
install -m 0644 "$file" torch-ext/gb10_qwen4_attention/device.ptx
