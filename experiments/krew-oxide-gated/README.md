# Qwen 4의 정규화 게이트를 CUDA Rust로 빌드하기

[450문항의 답변과 정오 변화](../../reports/qwen4-gb10/gate-quality.md)

[실험 카드](CARD.md) · [실제 GB10 결과와 한계](../../reports/qwen4-gb10/oxide-gated.md) · [Hugging Face 빌더 수정과 회귀 테스트](../../docs/hf-tvm-rust.md) · [Rust 커뮤니티 RMSNorm 통합](../../docs/hf-community-rs.md)

이 디렉터리는 한 연산을 위한 독립 실험이다. 기존 네 커널 패키지와 Rust 도구 모음이 다르다. 비교 대상은 이미 한 번의 커널 호출로 실행되는 [Triton 구현](../../kernels/gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/single.py)이다. Hub에 공개한 바이너리는 없다. `build.toml`의 이름은 로컬 스냅샷 구성에만 사용한다.

## 구현

[128채널 행](src/lib.rs)을 한 워프가 처리한다. 각 스레드가 BF16 네 개씩 같은 순서로 제곱합을 구한다. FP32 곱과 덧셈은 개별 반올림을 지정하고 16, 8, 4, 2, 1칸 XOR 셔플로 워프 안에서 합산한다. 역제곱근을 곱한 뒤 BF16으로 반올림하고, 다시 가중치를 곱한 뒤 BF16으로 반올림한다. 이 값에 FP32 시그모이드를 곱한 최종 값도 BF16으로 반올림한다.

[Python 진입점](tvm-ffi-ext/krew_oxide_gated/__init__.py)은 입력과 위치, 정렬, 추론 조건을 확인한다. `prepare()`는 장치당 한 번 입력 가능한 모든 BF16 게이트에 대한 FP32 시그모이드 표 256 KiB를 만들고 PyTorch와 자체 검사한다. 실제 호출에서 표를 읽고 결과를 한 번 쓴다. [TVM FFI의 스트림 연결](https://tvm.apache.org/ffi/reference/python/generated/tvm_ffi.use_torch_stream.html)을 통해 현재 PyTorch CUDA 스트림에서 실행한다. 그래프를 만들기 전에 표 준비를 마친다. Rust 내부에서는 길이와 출력 중첩, 정렬을 검사하고, TVM FFI 뷰 생성 시 형식, 장치와 연속성을 확인한다. 원시 FFI는 내부 구현이다.

## 필요한 빌드 환경

측정 장치는 Linux AArch64, NVIDIA GB10(sm_121), CUDA Toolkit 13.0이다. [커널 빌더의 실험적인 지원](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/docs/source/builder/writing-kernels.md#rust-cuda-oxide-experimental-and-subject-to-change)에 맞게 **별도** 환경을 쓴다.

1. Hugging Face [빌더 개발판](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1) 사본에 [세 수정안](../../docs/hf-tvm-rust.md#로컬에서-다시-검사하기)을 적용한다. 빌더와 함께 `cargo build --locked -p kernel-tool --bin kernel-tool`도 실행한다. 이후 두 실행 파일의 절대 경로를 사용한다.
2. [빌더 예제](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1/examples/kernels/relu-rust-cuda-oxide)가 참조한 CUDA Oxide [소스 리비전](https://github.com/drbh/cuda-oxide/tree/d9d4e379e9a80d1ce7c681d88a086aacec95ba23)과 [kernels-cuda-oxide](https://github.com/huggingface/kernels/tree/c2a76d9639e656279a563be16805ffc54d1fbcc2/kernels-cuda-oxide)를 `Cargo.lock`에 고정했다. [NVIDIA의 CUDA Rust 프로젝트](https://github.com/NVIDIA/cuda-rust)와 구분해 수정 포크의 커밋을 검토한다.
3. Python 3.12 환경에서 CMake 3.26 이상, Ninja, binutils, CUDA, GNU C++와 libclang이 필요하다. 빌드 시 `apache-tvm-ffi==0.1.14.post0`, `numpy==2.5.5`, `ninja==1.13.2`, `setuptools==84.2.1`, `packaging==26.4`, `wheel==0.48.0`을 썼다. `apache-tvm-ffi`가 제공하는 `tvm-ffi-config` 실행 파일이 같은 환경에 있어야 한다. 별도의 모델 측정 환경에는 위 TVM FFI 패키지와 [기존 GB10 환경](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)의 의존성, `pyarrow==22.0.0`이 필요하다. 휠은 PyTorch를 자동 설치하지 않는다.

## 빌드와 검사

`HF_SRC`와 `OXIDE`는 각각 로컬 빌더와 CUDA Oxide 소스 루트다. 다음 명령은 이 실험 디렉터리에서 실행한다. `OUT`에는 아직 만들지 않은 절대 경로를 쓴다. 외부 소스를 실행하기 전 변경 내역을 검토한다.

```bash
export KERNEL_BUILDER="$HF_SRC/target/debug/kernel-builder"
export KERNEL_TOOL="$HF_SRC/target/debug/kernel-tool"
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_PATH="$CUDA_HOME" CUDA_TOOLKIT_PATH="$CUDA_HOME"
export LIBCLANG_PATH=/usr/lib/llvm-18/lib
export BINDGEN_EXTRA_CLANG_ARGS="-isystem$(gcc -print-file-name=include)"
export RUSTUP_TOOLCHAIN=nightly-2026-10-11
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --component rustc-dev,rust-src,llvm-tools
BACKEND="$OXIDE/cuda-oxide/crates/rustc-codegen-cuda"
(cd "$BACKEND" && cargo build --locked --release)
export CUDA_OXIDE_BACKEND="$BACKEND/target/release/librustc_codegen_cuda.so"
cargo fetch --locked
BUILD_WHEEL=1 bash build-local.sh "$OUT"
"$KERNEL_TOOL" check-builds "$OUT"
python -BES check_build.py "$OUT"
```

빌드 스크립트는 Cargo를 오프라인으로 실행한다. 새 폴더에 소스를 복사하고 `create-pyproject`와 `local_install`을 거쳐 `kernel-tool hash`로 파일 목록을 만든다. 빌드 시 공유 라이브러리의 검색 경로를 넣지 않고 [Rust 파일 경로](rustc-remap.sh)를 변환한다. `BUILD_WHEEL=1`이면 새 소스 사본에서 PEP 517 휠까지 만든다. [검사기](check_build.py)는 메타데이터, 파일 집합, SHA-256, 휠의 RECORD와 TVM 의존성, 라이브러리 경로, GPU 바이너리와 레지스터 수를 확인한다. 해시는 파일 비교용이며 서명이 아니다.

## 단독 연산과 전체 모델

[실측에 쓴 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/73f074246424eec8ecfdc4425d1fa8a95cfceb5d/kernels)의 네 패키지를 별도로 빌드한다. `PACKAGES`에는 해당 `kernels` 폴더의 절대 경로, `CKPT`에는 검증된 Qwen4 스냅샷, `RUN`에는 새 측정 폴더 경로를 넣는다. `PY`는 모델 환경의 Python이다. TVM FFI와 PyTorch 버전을 확인하고 새 프로세스마다 한 번씩 실행한다.

```bash
mkdir -p "$RUN"
export HF_HUB_OFFLINE=1
"$PY" -IB offline.py "$OUT" --packages "$PACKAGES"
"$PY" -IB contract.py "$OUT/build" --packages "$PACKAGES" --sanitize
for tool in memcheck initcheck racecheck synccheck; do
  opts=()
  if [[ $tool == memcheck ]]; then opts=(--report-api-errors no); fi
  compute-sanitizer --error-exitcode 87 --tool "$tool" "${opts[@]}" \
    "$PY" -IB contract.py "$OUT/build" --packages "$PACKAGES" --sanitize
done
"$PY" -IB compare.py "$OUT/build" --packages "$PACKAGES" --model "$CKPT" --out "$RUN/oxide-gated.json"
"$PY" -IB compare.py "$OUT/build" --packages "$PACKAGES" --model "$CKPT" --out "$RUN/oxide-gated-baab.json" --reverse
python -BES audit.py "$RUN" --git
```

`memcheck`에서는 프레임워크가 확인용으로 수행하는 CUDA API 호출의 오류 출력만 제외한다. 장치 메모리 접근 검사는 유지한다. `offline.py`는 개인 캐시와 분리한 임시 디렉터리에서 같은 로컬 파일을 버전과 커밋으로 각각 읽는다. `audit.py`는 폴더를 생략하면 저장소에 포함한 두 측정의 해시까지 검사한다. 이때 `--git`에는 전체 Git 이력이 필요하다.
