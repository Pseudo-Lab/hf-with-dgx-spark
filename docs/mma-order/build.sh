#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export RUSTFLAGS="-C target-cpu=sm_121 -C target-feature=+ptx90 -C panic=abort"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export CARGO_TARGET_DIR="$tmp"
rustc --version
cargo build --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core
if test "$#" -eq 1 && test "$1" = "--write"; then
    cp "$tmp/nvptx64-nvidia-cuda/release/gb10_mma_order.ptx" device.ptx
fi
cmp "$tmp/nvptx64-nvidia-cuda/release/gb10_mma_order.ptx" device.ptx
sha256sum device.ptx
