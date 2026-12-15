#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
commit=995a63205eff9820d50bcdd66137a222c8f67cc2
if ! grep -Fqx "commit-hash: $commit" <<<"$(rustc -Vv)"; then
    echo 'Use rustc nightly-2026-12-15 with rust-src, llvm-tools and llvm-bitcode-linker' >&2
    exit 2
fi
export RUSTFLAGS="-C target-cpu=sm_121 -C target-feature=+ptx90 -C panic=abort"
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core
file=target/nvptx64-nvidia-cuda/release/gb10_qwen4_attention.ptx
grep -q '^\.target sm_121$' "$file"
ptxas -v --gpu-name sm_121 "$file" -o "$CARGO_TARGET_DIR/check.cubin"
install -m 0644 "$file" torch-ext/gb10_qwen4_attention/device.ptx
