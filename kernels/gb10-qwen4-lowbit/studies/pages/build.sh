#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
for path in rust pages.ptx pages.cubin target;do
    if [[ -e "$path" || -L "$path" ]];then
        echo "Choose a new scratch directory" >&2
        exit 2
    fi
done
if ! grep -Fqx "commit-hash: 995a63205eff9820d50bcdd66137a222c8f67cc2" <<<"$(rustc -Vv)";then
    echo "Use the same Rust nightly as compile.sh" >&2
    exit 2
fi
mkdir -p rust/src
cp "$src"/../../Cargo.{toml,lock} rust/
cp "$src/device.rs" rust/src/
export CARGO_NET_OFFLINE=true RUSTFLAGS="-C target-cpu=sm_121 -C target-feature=+ptx90 -C panic=abort"
export CARGO_TARGET_DIR="$PWD/target"
(cd rust && cargo build -j 2 --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core)
file="$CARGO_TARGET_DIR/nvptx64-nvidia-cuda/release/gb10_qwen4_lowbit.ptx"
test "$(grep -c '^\.visible \.entry ' "$file")" -eq 1
grep -q '^\.visible \.entry check_pages(' "$file"
cp "$file" pages.ptx
ptxas -v --gpu-name sm_121 "$file" -o pages.cubin
sha256sum pages.ptx
