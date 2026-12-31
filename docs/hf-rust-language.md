# Hugging Face의 Rust 커널을 새 빌더로 옮기기

[CUDA Rust와 TVM FFI 빌드](hf-tvm-rust.md) · [문서 변경안](kernel-builder-rust-doc.diff) · [오류 안내와 회귀 테스트 변경안](kernel-builder-rust-hint.diff) · [CLI 검사](check_rust_language.py) · [RMSNorm에 게이트 추가](hf-community-rs.md)

## Qwen 4 게이트를 옮기며 만난 설정 차이

[커뮤니티 Rust RMSNorm](https://github.com/huggingface/kernels-community-rs/tree/0c12668032a049c4173191dda42161643c8e505c/rmsnorm)의 [빌더 고정값](https://github.com/huggingface/kernels-community-rs/blob/0c12668032a049c4173191dda42161643c8e505c/rmsnorm/flake.lock)은 [90c6185](https://github.com/huggingface/kernels/tree/90c61854d8fbc9e563f34859bc469d6fc66fc552)다. 이 빌더는 원래 설정을 읽는다. [상위 프로젝트의 변경](https://github.com/huggingface/kernels/pull/1033) 이후인 [668d09c](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)로 설정 파일만 가져오면 두 항목에서 차례로 실패한다. 양쪽 모두 `edition = 6`이다.

| Rust CUDA 설정 | 고정한 이전 빌더 | 새 빌더 |
| --- | --- | --- |
| `language = "rust-cuda"`, `depends = []` | 허용 | 언어 이름 거부 |
| `language = "rust-cuda-oxide"`, `depends = []` | 언어 이름 거부 | 의존성 항목 거부 |
| `language = "rust-cuda-oxide"`, `depends` 생략 | 언어 이름 거부 | 허용 |

패키지의 빌더와 설정을 함께 옮긴다. 빈 Rust 의존성 목록은 생략한다. 값이 든 목록은 기존 의존성이 어디에서 제공됐는지 검토해야 한다. C++ 커널의 의존성 항목은 유지한다. [커뮤니티의 별도 갱신 논의](https://github.com/huggingface/kernels-community-rs/pull/8)는 빌더와 CUDA 바인딩도 다룬다. 여기서는 파서가 어느 항목을 읽는지 분리해 확인했다.

## 변경안의 범위

- [문서](kernel-builder-rust-doc.diff)에서는 공통 옵션 표에 `rust-cutile`을 추가하고 어느 언어에서 `depends`가 필수인지 적는다. 같은 에디션에서 바뀐 설정 두 가지를 함께 설명한다.
- [오류 안내](kernel-builder-rust-hint.diff)는 파싱이 실패한 경우에만 Rust 언어 설정을 확인한다. 원래 오류를 유지한 채 이전 이름이면 새 이름과 의존성 항목을 함께 안내하고, 새 이름이면 의존성 항목만 안내한다. 사용자의 파일과 허용되는 구성은 바꾸지 않는다.

## 확인한 범위

[커뮤니티 저장소](https://github.com/huggingface/kernels-community-rs/tree/0c12668032a049c4173191dda42161643c8e505c)의 `activation-rs`, `rmsnorm`, `flash-attn2-rs`를 위 표의 세 상태로 만들었다. 원본 `activation-cutile`, 합성 Rust CPU 구성 세 개, 관련 없는 언어 오류, 문법 오류를 더해 15개다. 소스는 실행하지 않고 고정 커밋의 설정만 새 임시 폴더에 쓴다.

| 빌더 | 명령별 허용 / 거부 | 3개 명령 전체 | 예상 결과와 일치 |
| --- | ---: | ---: | ---: |
| 커뮤니티 고정판 | 5 / 10 | 45 | 45 |
| 새 빌더 | 5 / 10 | 45 | 45 |
| 새 빌더와 오류 안내 수정안 | 5 / 10 | 45 | 45 |

허용된 파일의 **개수**가 같아도 파일은 다르다. 새 빌더의 변경 전후에는 개별 종료 코드까지 같았다. `check-config`, `update-build`, `create-pyproject` 135회 모두 원래의 설정을 보존했다. `create-pyproject`은 허용된 경우에만 CMake 파일을 생성했다. 이 결과는 설정 단계에 한정한다. 새 빌더에 수정안만 적용한 별도 사본에서 `kernels-common` 테스트 133개와 `kernel-builder` 바이너리 단위 테스트 33개가 통과했다.

## 로컬 재현

`KREW_REPO`는 이 저장소, `COMMUNITY`는 위 커뮤니티 커밋이 있는 로컬 저장소다. 빌더 소스는 각각 위 리비전의 독립된 작업 트리 세 개를 준비한다. `PINNED`는 이전 빌더, `CURRENT`와 `PATCHED`는 새 빌더의 수정 전과 후를 나타낸다. 의존성을 미리 받았다면 Cargo에 `--offline`을 사용할 수 있다.

```bash
git -C "$PATCHED" apply --check "$KREW_REPO/docs/kernel-builder-rust-"{doc,hint}.diff
git -C "$PATCHED" apply "$KREW_REPO/docs/kernel-builder-rust-"{doc,hint}.diff
for dir in "$PINNED" "$CURRENT" "$PATCHED"; do
  (cd "$dir" && cargo build --locked -p hf-kernel-builder --bin kernel-builder)
done
(cd "$PATCHED" && cargo test --locked -p kernels-common &&
  cargo test --locked -p hf-kernel-builder --bin kernel-builder)
python3 -BES "$KREW_REPO/docs/check_rust_language.py" "$COMMUNITY" \
  --pinned "$PINNED/target/debug/kernel-builder" \
  --current "$CURRENT/target/debug/kernel-builder" \
  --patched "$PATCHED/target/debug/kernel-builder"
```

## 상위 프로젝트에 제안할 내용

[기여 절차](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/CONTRIBUTING.md)에 맞춰 범위를 먼저 논의할 수 있도록 아래 문안을 준비했다. 외부 이슈나 PR은 제출하지 않았다.

> **Clarify edition 6 Rust migration errors in kernel-builder**
>
> I tried a local build of the Rust RMSNorm package for Qwen 4 on an NVIDIA GB10. With kernels-community-rs at 0c12668, the pinned builder reads the configuration. With kernel-builder at 668d09c, check-config first rejects the old Rust CUDA language name. After renaming it, check-config rejects the empty dependency list. Both files are edition 6, so update-build also stops at the parser.
>
> Would a short migration note and an extra diagnostic on parse failure be useful? The proposed change keeps the current schema and original error. A local test across 15 configurations and three commands kept all exit codes unchanged. I can send the documentation and diagnostic separately.
