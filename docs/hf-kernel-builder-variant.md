# 커널 빌더에 SDK 디렉터리 이름 그대로 전달하기

[Hugging Face 이슈 #1068](https://github.com/huggingface/kernels/issues/1068) · [제안 패치](kernel-builder-variant.diff) · [CLI 검사](check_hf_variant.py) · [검토한 원본](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)

## 무엇이 달랐나

Arm64용 SDK 이름에 CUDA와 Python 버전이 함께 있으면 빌드 디렉터리와 Nix 속성의 표기가 두 군데에서 다를 수 있다. [SDK 이름 생성기](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/nix-builder/lib/variants/sdk.nix)와 [속성 변환 규칙](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/nix-builder/lib/variants/names.nix)을 그대로 읽어 두 표기를 재현했다.

| 용도 | 이름 |
| --- | --- |
| 디렉터리 | `sdk-cuda-13.0-cpython-3.12-abi3-aarch64-linux` |
| Nix 속성 | `sdk-cuda-13_0-cpython-3_12-abi3-aarch64-linux` |

원래 `kernel-builder build --variant`는 두 번째 이름만 선택했다. 수정안은 먼저 flake가 표시한 이름과 완전히 일치하는지 확인한다. 일치하지 않으면 숫자 두 덩어리를 점으로 이은 버전만 변환한 후 같은 목록에서 다시 찾는다. `x86.64`를 `x86_64`로 해석하지 않고, 목록에 없는 아키텍처나 버전을 추정해 선택하지 않는다. 개발·테스트 셸은 기존과 같이 각자의 아키텍처 목록을 사용한다.

이 저장소의 현재 네 커널은 `torch-cuda` 형식이라 이름이 달라지지 않는다. 이 변경은 버전이 있는 SDK를 빌드하는 사람을 위한 것이다. 모델의 실행 파일과 추론 결과에는 영향이 없다.

## 명령행 검사 결과

각 조건에서 `build`, `devshell`, `testshell`에 16가지 이름을 각각 전달했다. 검증은 한 명령에서 이름을 고르는 것과 그 이름이 가리키는 결과가 같은지까지 포함한다.

| 48개 호출의 구성 | 원본 | 수정 후 |
| --- | ---: | ---: |
| 기존에 허용한 이름 15개 | 15개 선택 | 15개 선택 |
| 온점이 들어간 버전 또는 두 표기가 섞인 15개 | 15개 거부 | 15개 선택 |
| 잘못된 표기, 버전, 아키텍처 범위 18개 | 18개 거부 | 18개 거부 |

- GB10 시스템에서 Nix 2.18.1로 의존성이 없는 작은 flake를 평가했다. `build`에서는 실제 `nix build`로 선택한 파일에 원래 디렉터리 이름을 기록하고 `result`에서 확인했다. 셸은 대화형으로 들어가는 대신 `nix develop`이 받은 대상을 기록하고 동일 속성을 `nix eval`로 조회했다. SDK 전체 컴파일, 게시, 원격 브랜치 변경은 수행하지 않았다.
- 소스 압축본을 풀어 측정한 기본 빌더와 패치를 적용한 빌더 모두 위 결과를 재현했다. Rust 단위 테스트는 원본 33개에서 수정 후 35개로 늘었고 전부 통과했다. 빌더의 `cargo clippy --no-deps -- -D warnings`도 통과했다. [바이트코드 제외](hf-kernel-builder-bytecode.md), [빌드별 커밋](hf-kernel-builder-batches.md), [파일 수 검사](hf-kernel-builder-file-limit.md)까지 함께 적용하면 테스트 42개가 통과하고 같은 48가지 분류를 유지했다.

## 재현

[고정 소스 압축본](https://codeload.github.com/huggingface/kernels/tar.gz/668d09cb75f62ddd58ee01199b2d058562ac8bd1)을 `ARCHIVE`로 지정한다. 검사기는 파일의 SHA-256을 먼저 확인한다. Cargo에 잠금 파일의 의존성이 있고 Nix의 `nix-command`, `flakes` 및 샌드박스를 사용할 수 있는 환경이 필요하다. GPU와 모델 파일은 필요 없다.

```bash
python3 -BES docs/check_hf_variant.py "$ARCHIVE"
```
