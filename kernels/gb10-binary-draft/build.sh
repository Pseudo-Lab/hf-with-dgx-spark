#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash compile.sh
image=nixos/nix@sha256:746280551ddc1c72177d1a597c05eacac86dfaa18d5d649bf86411278bcd5470
ref=github:huggingface/kernels/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f
config='experimental-features = nix-command flakes
sandbox = true
extra-substituters = https://huggingface.cachix.org
extra-trusted-public-keys = huggingface.cachix.org-1:ynTPbLS0W8ofXd9fDjk1KvoFky9K2jhxe6r4nXAkc/o=
max-jobs = 3
cores = 8'
# Build in a disposable checkout so Docker never mounts the developer's home or venv.
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
git clone -q --no-local --depth 1 "$(git rev-parse --show-toplevel)" "$stage"
rel="$(git rev-parse --show-prefix)"
target="$stage/$rel"
mkdir -p "$target"
rm -rf "${target:?}"/{torch-ext,tests,benchmarks}
cp -r src Cargo.toml Cargo.lock compile.sh build.toml flake.nix CARD.md LICENSE torch-ext benchmarks tests "$target/"
if [[ -f flake.lock ]]; then cp flake.lock "$target/"; fi
find "$target" -name __pycache__ -type d -prune -exec rm -rf {} +
git -C "$target" add -A .
docker run --rm -v krew-gb10-nix-236:/nix -v krew-gb10-nix-cache:/root/.cache/nix \
  -v "$stage:/work" -w "/work/$rel" -e "NIX_CONFIG=$config" -e "OWNER=$(id -u):$(id -g)" \
  -e "REF=$ref" "$image" bash -euc '
    trap "chown -R $OWNER /work" EXIT
    git config --global --add safe.directory /work
    kb=$(nix build --no-link --print-out-paths --accept-flake-config "$REF#kernel-builder")/bin/kernel-builder
    "$kb" check-config .
    nix flake lock
    git add flake.lock
    "$kb" build-and-copy -L .
    "$kb" check-builds build
  '
cp "$target/flake.lock" .
mkdir -p build
cp -r "$target/build/." build/
