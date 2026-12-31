#!/usr/bin/env bash
# Keep absolute paths from Rust source_location! out of the local binaries.
# Use the CUDA Oxide RUSTFLAGS from kernel-builder unmodified.
set -eu
if [[ " $* " != *" --crate-name "* ]]; then
    exec "$@"
fi
exec "$@" \
    --remap-path-prefix="$HOME=/build/home" \
    --remap-path-prefix="${CARGO_HOME:-$HOME/.cargo}=/build/cargo" \
    --remap-path-prefix="${RUSTUP_HOME:-$HOME/.rustup}=/build/rustup" \
    --remap-path-prefix="$PWD=/build/crate"
