#!/usr/bin/env bash
# Build in a fresh local directory. Neither edits nor uploads the source tree.
set -euo pipefail
if [[ $# != 1 || -e $1 || -L $1 ]]; then
    echo "Usage: KERNEL_BUILDER=... KERNEL_TOOL=... CUDA_OXIDE_BACKEND=... bash build-local.sh NEW_DIRECTORY" >&2
    exit 2
fi
: "${KERNEL_BUILDER:?Path to the reviewed, patched kernel-builder binary}"
: "${CUDA_OXIDE_BACKEND:?Path to librustc_codegen_cuda.so}"
builder=$(realpath -e "$KERNEL_BUILDER")
tool=$(realpath -e "${KERNEL_TOOL:?Path to the kernel-tool binary}")
test -x "$tool"
export CUDA_OXIDE_BACKEND=$(realpath -e "$CUDA_OXIDE_BACKEND")
test -x "$builder" && test -f "$CUDA_OXIDE_BACKEND" || exit 3
export RUSTUP_TOOLCHAIN=nightly-2026-10-11
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export CUDA_PATH="$CUDA_HOME" CUDA_TOOLKIT_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib/llvm-18/lib}
export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:--isystem$(gcc -print-file-name=include)}"
export LD_LIBRARY_PATH="$CUDA_HOME/nvvm/lib64:$CUDA_HOME/lib64:$(rustc --print sysroot)/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
python=$(command -v python)
"$python" -c 'import tvm_ffi, importlib.metadata as m; print("apache-tvm-ffi",m.version("apache-tvm-ffi"))'
src=$(cd "$(dirname "$0")" && pwd)
export RUSTC_WRAPPER="$src/rustc-remap.sh"
test -x "$RUSTC_WRAPPER"
export CXXFLAGS="-ffile-prefix-map=$HOME=/build/home"
export LDFLAGS="-Wl,-s"
mkdir -m 700 -- "$1"
cd -- "$1"
cp -R "$src"/{src,tvm-ffi-ext,Cargo.toml,Cargo.lock,rust-git-hashes.json,build.toml,LICENSE} .
"$builder" create-pyproject .
cmake -B _obj -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_ALL_SUPPORTED_ARCHS=ON -DCMAKE_SKIP_RPATH=ON \
    -DPython_EXECUTABLE="$python" -DGPU_LANG=CUDA -DCUDA_OXIDE_BACKEND="$CUDA_OXIDE_BACKEND"
cmake --build _obj --parallel "$CARGO_BUILD_JOBS" --target local_install
cmp "$src/Cargo.lock" Cargo.lock
test -f build/tvm-ffi01-cu130-aarch64-linux/metadata.json
for so in build/*/*.so; do
    dynamic=$(readelf -d "$so")
    if grep -Eq '\((RUNPATH|RPATH)\)' <<<"$dynamic"; then
        echo "Unexpected library search path in $so" >&2
        exit 4
    fi
done
"$tool" hash .
cuobjdump --dump-resource-usage build/*/*.so
sha256sum build/*/*.so
if [[ ${BUILD_WHEEL:-0} == 1 ]]; then
    mkdir wheel-src
    cp -R src tvm-ffi-ext Cargo.toml Cargo.lock rust-git-hashes.json build.toml LICENSE wheel-src/
    (
        cd wheel-src
        "$builder" create-pyproject .
        export CMAKE_GENERATOR=Ninja MAX_JOBS="$CARGO_BUILD_JOBS"
        export CMAKE_ARGS="-DPython_EXECUTABLE=$python -DCMAKE_SKIP_RPATH=ON -DGPU_LANG=CUDA -DBUILD_ALL_SUPPORTED_ARCHS=ON -DCUDA_OXIDE_BACKEND=$CUDA_OXIDE_BACKEND"
        uv build --python "$python" --offline --no-build-isolation --wheel
        cmp "$src/Cargo.lock" Cargo.lock
    )
fi
