#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
for path in rust probe.ptx probe.cubin keys.json target;do
    if [[ -e "$path" || -L "$path" ]];then
        echo "Use a new scratch directory" >&2
        exit 2
    fi
done
if ! grep -Fqx "commit-hash: 995a63205eff9820d50bcdd66137a222c8f67cc2" <<<"$(rustc -Vv)";then
    echo "Use the same Rust nightly as compile.sh" >&2
    exit 2
fi
python3 -BES "$src/generate.py"
export CARGO_NET_OFFLINE=true RUSTFLAGS="-C target-cpu=sm_121 -C target-feature=+ptx90 -C panic=abort"
export CARGO_TARGET_DIR="$PWD/target"
cd rust
cargo build -j 2 --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core
file="$CARGO_TARGET_DIR/nvptx64-nvidia-cuda/release/gb10_qwen4_lowbit.ptx"
cp "$file" ../probe.ptx
ptxas -v --gpu-name sm_121 "$file" -o ../probe.cubin


test "$(grep -c '^\.visible \.entry ' "$file")" -eq 48
