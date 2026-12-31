#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
if [[ $# != 1 ]]; then
    echo "Pass the gb10-qwen4-lowbit source directory from 05b59ba" >&2
    exit 2
fi
LOW="$(cd "$1" && pwd)"
for path in rust probe.ptx probe.cubin keys.json target hashes;do
    if [[ -e "$path" || -L "$path" ]];then
        echo "Use a new scratch directory" >&2
        exit 2
    fi
done
if ! grep -Fqx "commit-hash: 995a63205eff9820d50bcdd66137a222c8f67cc2" <<<"$(rustc -Vv)";then
    echo "Use the same Rust nightly as compile.sh" >&2
    exit 2
fi
n=$(python3 -BES "$src/generate.py" "$LOW")
export CARGO_NET_OFFLINE=true RUSTFLAGS="-Awarnings -C target-cpu=sm_121 -C target-feature=+ptx90 -C panic=abort"
export CARGO_TARGET_DIR="$PWD/target"
cd rust
cargo build -j 2 --locked --release --target nvptx64-nvidia-cuda -Zbuild-std=core
file="$CARGO_TARGET_DIR/nvptx64-nvidia-cuda/release/gb10_qwen4_lowbit.ptx"
cp "$file" ../probe.ptx
ptxas -v --gpu-name sm_121 "$file" -o ../probe.cubin

test "$(grep -c '^\.visible \.entry ' "$file")" -eq "$n"

cd ..
sha256sum --check <<'SHA'
b03244618f79a2ba14f2966e339c2ef332a531bf7dfe253ed161020581cdb547  probe.ptx
af6d5541cd2ce087dfb2924ba0778cb79d1bd7c77f5a690dffe82c423add60cd  keys.json
SHA
