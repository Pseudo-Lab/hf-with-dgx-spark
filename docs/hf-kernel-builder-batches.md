# Hugging Face Kernel Builder에서 빌드 하나를 한 커밋에 담기

[공개 이슈 #986](https://github.com/huggingface/kernels/issues/986) · [제안 패치와 Rust 테스트](kernel-builder-batches.diff) · [로컬 재현](check_hf_batches.py) · [패키지 검사](hf-snapshot.md)

## GB10과 관련된 문제

Hugging Face에서 AArch64용 빌드가 일부만 올라가 메타데이터를 읽을 수 없었던 사례가 보고됐다. [검토한 빌더](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/upload.rs#L331-L391)는 저장소에 반영할 작업을 1,000건씩 나눈다. [기존 파일을 지우는 작업](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/upload.rs#L807-L852)이 모든 새 파일 기록보다 앞선다. 같은 빌드의 삭제와 추가가 서로 다른 커밋에 들어갈 수 있다.

**현재 KREW 패키지는 네 개 모두 단독으로는 한도 안에 있다.** [실제 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/303da51c1885a7b925cd4c3b08a75cafd8e96e0a/kernels)의 파일 목록을 사용했다. 검증기는 빌드의 출처, 카드, 파일별 SHA-256을 먼저 확인한다. 각 실험은 독립적으로 진행했다.

## 중간에 끊기면 어떤 파일이 남나

실제 파일 이름으로 만든 빈 파일을 여러 개의 가상 빌드 디렉터리에 넣고 디렉터리당 삭제 대상 1개를 더했다. 빌더의 Rust 함수 `collect_build_commit_ops`로 추가·삭제 목록을 얻었다. 첫 커밋만 성공했다면 **일부 작업만 반영된 빌드 수**가 얼마인지 계산했다. 원격 쓰기나 실제 네트워크 실패를 유발하지 않았다. 가상 디렉터리 수는 지원 GPU 또는 배포한 빌드 수를 뜻하지 않는다.

| 패키지 | 실물 빌드 파일 | 가상 빌드 수 | 작업 수 | 기존 첫 커밋 | 수정 첫 커밋 | 부분 반영 전 → 후 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RMSNormGated | 8 | 125 | 1,125 | 1,000 | 999 | 16 → 0 |
| 어텐션 | 35 | 32 | 1,152 | 1,000 | 972 | 5 → 0 |
| 초안 | 8 | 125 | 1,125 | 1,000 | 999 | 16 → 0 |
| 저비트 추론 | 46 | 24 | 1,128 | 1,000 | 987 | 3 → 0 |

저비트 추론에서는 24개 빌드의 삭제가 먼저 끝난다. 첫 번째 커밋의 남은 976칸에 21개 빌드의 파일 966개와 그다음 빌드의 10개 파일이 들어간다. 마지막 3개 빌드는 일부 작업만 반영된다. 수정안은 첫 커밋에서 21개를 마치고 나머지 3개는 다음 커밋에 함께 넣는다. 단일 빌드만 담은 대조군 4개에서는 두 구현 모두 첫 커밋에서 끝났다.

## 수정안의 범위

- `build/<variant>/` 바로 아래 디렉터리 이름으로 작업을 모은다. 빌드별 순서를 유지해 먼저 삭제하고 추가한다. 이름이 비슷한 디렉터리를 구별한다. 빌드 밖의 파일은 한 묶음으로 먼저 처리한다. `.gitattributes`도 기존 순서를 지킨다.
- 다음 묶음을 넣으면 1,000건을 넘길 때만 다음 커밋을 연다. 어느 브랜치든 한 묶음 자체가 1,000건을 넘으면 첫 파일 커밋을 보내기 전에 오류를 낸다. 이 제한은 빌드 밖의 파일 묶음에도 적용된다. 파일 수집 이전에 실행하는 저장소 또는 빈 브랜치 생성 단계는 바꾸지 않는다.
- 개별 커밋이 온전히 반영된다는 가정하에 한 빌드가 커밋 경계에 걸치는 일을 막는다. 여러 빌드 전체를 동시에 교체하거나 완료한 커밋을 되돌리는 기능은 없다. [브랜치 복구 논의](https://github.com/huggingface/kernels/issues/1021)와 별개다. 서명 확인과 로더 동작은 이번 모의 실험의 범위 밖이다.
- 검토 시점 개발판에서 기존 단위 테스트 33개, 새 테스트 3개를 모두 통과했다. [Python 캐시 제외 패치](hf-kernel-builder-bytecode.md)를 함께 적용하면 37개가 통과했다. 네 패키지의 단독 및 확장 사례는 양쪽 모두 삭제 대상, 경로 중복·누락, 배치 크기와 분할 수를 확인했다.

## 재현

[빌더 소스 아카이브](https://codeload.github.com/huggingface/kernels/tar.gz/668d09cb75f62ddd58ee01199b2d058562ac8bd1)를 `ARCHIVE`로, 로컬 네 패키지 상위 경로를 `PACKAGES`로 지정한다. 위 표의 수치를 재현하려면 위 커밋에서 빌드한다. 검증기는 입력 아카이브의 SHA-256을 검사한다. Rust와 Cargo 잠금 파일에 해당하는 의존성이 로컬에 있어야 한다.

```bash
python3 -BES docs/check_hf_batches.py "$ARCHIVE" --packages "$PACKAGES"
python3 -BES docs/test_hf_snapshot.py
```

상위 프로젝트의 별도 작업 사본에서 `PATCH`를 이 저장소의 `docs/kernel-builder-batches.diff` 절대 경로로 두고 실행할 수 있다.

```bash
git apply --check "$PATCH"
git apply "$PATCH"
cargo test --locked --offline -p hf-kernel-builder --bin kernel-builder
```

## 검토 요청 초안

[기여 지침](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/CONTRIBUTING.md)에 따라 공개 이슈에서 방향을 먼저 확인할 수 있도록 작성했다. 아래 내용은 제출하지 않았다.

> We reproduced #986 offline using file lists from four GB10 kernels. With 24 copies of a 46-file variant and one stale file per copy, stopping after 1,000 operations leaves three variants partially updated. Would you welcome grouping deletes and additions by variant, validating every branch before the first file commit, and rejecting any group over the limit? How should the CLI treat collections of more than 1,000 non-build files? AI assisted with the local reproduction, proposed implementation and tests.
