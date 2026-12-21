#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export RUSTFLAGS="-C target-cpu=sm_121 -C target-feature=+ptx90 -C panic=abort"
export CARGO_BUILD_JOBS=1
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export CARGO_TARGET_DIR="$tmp"
rustc --version
cargo build --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core
input="$tmp/nvptx64-nvidia-cuda/release/gb10_mx_expert.ptx"
# The inline assembly uses family-specific conversions and block scales.
# Rust emits the generic NVPTX header. Require the expected input first.
grep -qxF '.version 9.0' "$input"
grep -qxF '.target sm_121' "$input"
sed -e 's/^\.version 9\.0$/.version 9.2/' \
    -e 's/^\.target sm_121$/.target sm_121a/' "$input" > "$tmp/device.ptx"
if test "$#" -eq 1 && test "$1" = --write; then
    cp "$tmp/device.ptx" device.ptx
fi
cmp "$tmp/device.ptx" device.ptx
sha256sum device.ptx
