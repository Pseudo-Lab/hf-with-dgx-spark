# Hugging Face 빌더에서 CUDA Rust와 TVM FFI 패키지 확인하기

[GB10 빌드 안내](hf-snapshot.md) · [재현 검사기](check_hf_tvm.py) · [Rust 설정 이전과 CLI 검사](hf-rust-language.md) · [CUDA Rust 예제](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1/examples/kernels/relu-rust-cuda-oxide)

Qwen 4의 정규화 커널을 [빌더의 실험적인 Rust CUDA 방식](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/docs/source/builder/writing-kernels.md#rust-cuda-oxide-experimental-and-subject-to-change)으로 옮기는 과정에서 발견한 문제들이다. 표의 링크는 리뷰할 수 있는 변경안이다. 수정은 분리된 로컬 소스 사본에서만 검증했다.

| 문제 | 재현 | 변경안 |
| --- | --- | --- |
| 빌드와 실행 의존성 | `tvm-ffi`라는 배포본은 `tvm_ffi` 모듈을 제공하지 않았고 생성된 메타데이터에 실행 의존성이 없었다. | [Apache 배포본 명시, 휠의 파일 배치와 회귀 테스트](kernel-builder-tvm-wheel.diff) |
| 설치한 휠에서 불러오기 | 새 디렉터리에서 처음 빌드하면 `_ops.py`가 빠지고 공유 라이브러리가 패키지 안의 한 단계 더 깊은 폴더에 복사됐다. | 위와 같은 수정으로 생성된 로더와 라이브러리를 같은 폴더에 둔다. |
| Rust 링크 순서 | `--as-needed`를 쓰는 Linux에서 14종의 TVM FFI 함수가 공유 라이브러리에 있어도 링크에 실패했다. | [개발판](kernel-builder-tvm-link.diff) · [안정판](kernel-builder-tvm-link-stable.diff) |
| CMake로 직접 로컬 설치 | `Python_EXECUTABLE`만 지정하면 메타데이터 스크립트를 인터프리터 없이 실행하다 실패했다. | [빌더가 찾은 Python 사용](kernel-builder-tvm-local.diff) |

## GB10에서 Qwen 4를 적용해 본 결과

[CUDA Rust 게이트](../experiments/krew-oxide-gated/README.md)를 이 세 수정안과 함께 빌드했다. [두 번의 전체 모델 교차 측정](../reports/qwen4-gb10/oxide-gated.md)에서 508,559,360개 원시 로짓의 해시와 캐시가 원본에 일치했다. 디코딩 변화는 첫 실행 +0.58%, 역순 실행 −0.12%였다. 빌더 호환성의 근거로 사용하며 전체 모델의 일관된 가속으로 해석하지 않는다.

## 무엇을 바꾸었나

- [Apache의 설치 안내](https://tvm.apache.org/ffi/)와 [kernels의 선택 의존성](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/pyproject.toml#L31-L56)에 맞춰 `apache-tvm-ffi>=0.1.9,<0.2.0`을 [빌드와 실행 메타데이터](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/pyproject/templates/tvm_ffi/pyproject.toml)에 넣었다. 확인한 [tvm-ffi 0.1](https://pypi.org/project/tvm-ffi/0.1/)의 소스 아카이브에는 `tvm/__init__.py`만 있었다. 파일 목록을 읽었고 이 배포본을 실행하지 않았다. setuptools 84.2.1에서는 기존 `setup.py`의 `install_requires`를 덮어쓰는 경고와 `Requires-Dist` 누락을 확인했다.
- 의존성만 수정한 휠은 `ModuleNotFoundError: No module named 'relu_tvm_ffi._ops'`로 실패했다. [로더 생성](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/pyproject/templates/tvm_ffi/preamble.cmake#L271-L275)은 Python 파일 복사 뒤에 일어날 수 있다. 그래서 [빌드 명령](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/pyproject/templates/tvm_ffi/setup.py#L116-L150)에서 로더를 한 번 더 복사하고 이미 이름에 포함된 연산 이름을 디렉터리로 추가하지 않도록 했다.
- [TVM FFI와 Rust를 연결하는 순서](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/pyproject/templates/tvm_ffi/tvm-ffi-extension.cmake#L21-L32)를 바꿨다. `libtvm_ffi.so`보다 그 함수를 부르는 Rust 정적 아카이브를 먼저 둔다. 개발판의 CUDA 예제에서 발생한 미해결 참조 99건을 14개 이름으로 정리해 `nm -D`로 모두 찾았다. 같은 아카이브에서 순서만 바꿔 다시 링크했다. `--as-needed`와 `--no-undefined`는 유지했다. 두 버전의 CMake 대상 이름이 달라 패치도 두 개다.
- [local_install](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/pyproject/templates/tvm_ffi/build-variants.cmake#L261-L281)의 CPU·GPU 양쪽에서 `find_package(Python)`으로 찾은 인터프리터를 사용한다. 직접 구성할 때 `-DPython3_EXECUTABLE=…`을 함께 넘겨도 이 문제를 피할 수 있다.

## 재현한 범위

- [0.19.1](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernel-builder/Cargo.toml)과 [0.20.0 개발판](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/Cargo.toml)에서 추가한 Rust 회귀 테스트가 먼저 실패했다. 수정 후 바이너리 테스트와 신규 테스트가 각각 63+1개, 33+1개 통과했다.
- Ubuntu AArch64와 Python 3.12에서 두 버전의 `relu-tvm-ffi` 및 `relu-rust`를 각기 처음부터 빌드했다. PEP 517로 만든 휠 네 개에서 의존성과 로더, 공유 라이브러리의 상대 경로를 검사했다. 각 휠을 다른 새 가상 환경에 설치해 `apache-tvm-ffi` 0.1.16과 NumPy 2.5.5에서 크기 1, 2, 7, 64, 4,097의 FP32 출력 4,171개를 원시 비트로 비교했다. 모두 일치했다.
- 두 리비전 모두 Rust CPU 예제의 링크가 수정 전 실패했다. 수정 후 `readelf -d`에서 `libtvm_ffi.so` 의존성을 확인했다. 로컬 설치 대상으로 만든 모듈로도 4,097개씩 확인했다. CPU에서 링크 문제를 재현할 수 있다. GPU 연산 시간과는 별개다.

## 로컬에서 다시 검사하기

다음은 별도 사본에 적용하는 검사다. `PATCHES`는 이 프로젝트의 `docs` 절대 경로, `SRC`는 검토할 Hugging Face 소스 사본의 절대 경로다. Linux, Python 3.12, C++ 컴파일러, CMake, Rust, uv가 필요하다. Cargo 의존성과 Python 패키지를 미리 받아 둔 경우에는 네트워크가 필요 없다.

```bash
cd "$SRC"
LINK=kernel-builder-tvm-link.diff
# 0.19.1 스냅샷이면 아래 줄을 사용한다.
# LINK=kernel-builder-tvm-link-stable.diff
git apply --check "$PATCHES/kernel-builder-tvm-wheel.diff" "$PATCHES/$LINK" "$PATCHES/kernel-builder-tvm-local.diff"
git apply "$PATCHES/kernel-builder-tvm-wheel.diff" "$PATCHES/$LINK" "$PATCHES/kernel-builder-tvm-local.diff"
cargo test --locked --offline -p hf-kernel-builder --bin kernel-builder --test tvm_ffi_dependencies
cargo build --locked --offline -p hf-kernel-builder --bin kernel-builder
python3 -BIS "$PATCHES/check_hf_tvm.py" "$SRC" "$SRC/target/debug/kernel-builder" --offline
```

검사기는 검토한 로컬 예제와 빌더를 실행한다. `--offline`을 빼면 uv가 필요한 Python 의존성을 받을 수 있다. Cargo는 예제에도 `--offline`에 해당하는 설정을 사용한다. 예제 캐시를 처음 준비한다면 `examples/kernels/relu-rust`에서도 `cargo fetch --locked`를 실행한다.

## Suggested issues for maintainers

1. A clean TVM wheel can omit the generated Python loader and place the extension one level below it. The generated build requirements also resolve to a different distribution than the Apache runtime. A fresh wheel build followed by installation into an empty environment reproduces this on Linux AArch64.
2. The Rust static archive needs to precede libtvm_ffi on toolchains with `--as-needed`. The CPU example reproduces this with `-Wl,--as-needed,--no-undefined`. The CUDA Oxide example also fails to resolve `TVMFFIEnvGetStream` until the link order changes.
3. Direct CMake configuration with only `Python_EXECUTABLE` leaves the local metadata command without its interpreter. Building the `local_install` target reproduces it without publishing anything.

AI assisted with diagnosis, implementation and local tests. These notes are for human review. No upstream issue, pull request or Hub upload was submitted.
