# 커널 파일 수를 전송 전에 확인하기

[Hugging Face 이슈 #1021](https://github.com/huggingface/kernels/issues/1021) · [빌드별 커밋 경계](hf-kernel-builder-batches.md) · [추가 패치](kernel-builder-file-limit.diff) · [실제 CLI 재현기](check_hf_file_limit.py) · [검토한 빌더](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/upload.rs)

## 발생 조건

Hugging Face에 보고된 사례에서 서버는 버전 브랜치의 파일 수가 50,712개가 되는 시점에 50,000개 한도를 이유로 한 커밋을 거절했다. 당시 일부 커밋은 이미 반영된 상태였다. [Hub 저장소 문서](https://huggingface.co/docs/hub/storage-limits)에는 일반적인 성능을 위해 파일 수를 10만 개 미만으로 유지하라는 권고가 있다. 저장소마다 적용할 수 있는 한도가 같다고 전제하지 않고, 검토용 수정안은 `--max-files-per-ref COUNT`로 양수를 지정한 경우에만 검사한다.

이 GB10 프로젝트의 **실제 빌드 네 개는 각기 수십 개 파일**이다. 규모가 큰 커널의 배포 문제를 확인하기 위해 작은 가상 파일로 목표 개수를 재현했다. 원래 문제가 발생한 저장소나 KREW Hub에는 접근하지 않는다.

## 기존 동작과 제안

1. [앞의 패치](kernel-builder-batches.diff)는 한 빌드의 삭제·추가 작업을 같은 커밋에 담는다. 단독으로는 브랜치 파일 수가 한도를 넘는 경우를 잡지 못한다.
2. 추가 패치는 `upload`와 `build-and-upload`에 같은 선택 옵션을 둔다. 기존 PR을 업데이트하는 경우에는 그 PR이 가리키는 파일 목록을 사용한다. 재귀적으로 가져온 목록에서 디렉터리를 제외하고 **경로 집합**에 순서대로 추가와 삭제를 반영한다. 같은 경로의 파일 교체는 개수를 늘리지 않는다.
3. 각 커밋을 모두 적용한 직후의 파일 수를 계산한다. 나중에 삭제할 파일이 있어도 이전 커밋에서 한도를 넘으면 어느 브랜치에도 첫 파일 커밋을 보내지 않는다. 어떤 참조에서 몇 번째 커밋이 문제였으며 파일 수와 한도가 얼마인지 알려 준다.
4. 옵션 사용 중에는 파일 목록을 가져오지 못하면 검사를 중단한다. 기존의 빈 목록 대체가 그대로 적용되면 실제 파일 수를 과소평가할 수 있다. 처음 만든 빈 저장소에서 목록을 제공하지 않는 경우에도 이 옵션은 중단한다. 생략한 경우 기존의 오류 처리 방식을 유지한다.

## 실제 명령에서의 동작

두 패치를 적용한 Rust 실행 파일로 비교했다. `HF_ENDPOINT`는 `127.0.0.1`의 임시 서버에 고정했다. 서버는 한 페이지에 파일 최대 2,000개와 디렉터리 항목을 반환하고, 다음 페이지는 `Link` 헤더로 연결한다. 브랜치마다 50,000개를 넘기는 파일 커밋을 거절하도록 별도로 구현했다.

| 모의 조건 | 확인한 결과 |
| --- | --- |
| `v1`의 시작 파일 수 48,711개, 옵션 생략 | `main`의 카드 1건과 `v1`의 두 커밋을 반영했다. `v1`은 48,712 → 49,712개가 됐고, 다음 50,712개 요청은 서버가 거부했다. |
| 위와 같은 시작 상태, 한도 50,000 | `v1`의 25페이지를 모두 읽고 세 번째 커밋의 50,712개를 예측했다. 최초 파일 요청 전에 중단했다. |
| 기존 50,000개, 교체 작업 999건과 카드 1건 | 한 커밋 안에서 기존 파일을 덮어쓰고 오래된 파일을 제거했다. 총 50,000개로 성공했고 파일의 내용과 경로를 대조했다. |
| 기존 50,000개, 교체 작업 1,000건과 카드 1건 | 최종 50,000개지만 첫 커밋의 카드 추가로 50,001개가 된다. 첫 파일 전송 전에 중단했다. |
| `main`만 한도를 초과 | 50,001개가 될 `main`을 지목하고 `v1`도 그대로 뒀다. |
| `main` 첫 페이지 또는 `v1` 두 번째 페이지에서 HTTP 400 | 해당 참조를 지목하고 양쪽 모두 파일을 보내지 않았다. |
| 기존 PR의 가상 참조 `refs/pr/7`에 5개, 대상 브랜치에 1개, 한도 6개 | PR의 기존 5개에 3개를 더해 8개가 된다는 오류를 반환했다. 실제 PR을 만들지 않았다. |
| 한도 0 | 인수 파싱 단계에서 거부했다. |

검사에서 거부된 경우 사전 전송 요청과 파일 커밋 요청이 모두 0개인지, 두 브랜치의 파일 내용이 보존됐는지 확인했다. 옵션을 끈 채로 [중단 지점 일곱 곳](hf-kernel-builder-batches.md#실제-cli에-중단을-걸어-확인하기)의 회귀 검사와 재시도도 통과했다.

**해결 범위**는 파일 수를 사전에 알 수 있는 경우다. 서버와 통신하기 전에 무조건 중단하는 기능은 아니다. 파일 목록 조회보다 앞선 저장소·빈 브랜치 생성은 그대로이고, 목록을 가져온 뒤 다른 사람이 추가한 파일은 알 수 없다. 서버 정책 변경, 실제 서명 실패나 네트워크 중단으로 이미 진행된 커밋을 원상 복구하지 않는다. 이슈에서 논의한 브랜치 삭제와 재생성은 구현하지 않았다.

## 재현과 검토

[고정 아카이브](https://codeload.github.com/huggingface/kernels/tar.gz/668d09cb75f62ddd58ee01199b2d058562ac8bd1)를 `ARCHIVE`로 지정한다. 검증기는 파일 해시를 확인하고 임시 디렉터리에 압축을 풀어 두 패치를 순서대로 적용한다. Rust와 Cargo의 잠금 파일에 지정된 의존성이 로컬에 있어야 한다. 두 번째 명령은 Python 표준 라이브러리만 사용한다.

```bash
python3 -BES docs/check_hf_file_limit.py "$ARCHIVE"
python3 -BES docs/test_hf_snapshot.py
```

- `kernel-builder` 단위 테스트는 빌드 경계와 파일 수 패치 조합으로 39개, [바이트코드 제외 패치](kernel-builder-bytecode.diff)까지 적용하면 40개 통과했다. 두 CLI 하위 명령에서 도움말 출력과 자동 생성 문서도 확인했다.
- 이 장치의 Rust nightly에서 원본과 패치 모두 Clippy 경고가 5개다. `kernels-common/src/signing/receipt.rs`의 불필요한 참조 4개와 `kernel-builder/src/develop.rs`의 문자열 복제 1개다. 전체 `-D warnings`는 실패했다. 이 두 진단만 허용하면 나머지 경고를 오류로 승격해도 통과했다.
- [기여 지침](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/CONTRIBUTING.md)에 맞춰 먼저 쟁점을 논의할 수 있도록 아래 제안을 작성했다. 외부로 제출하지 않았다.

> Would the preflight portion of #1021 be useful independently of rollback? We tested an optional per-ref file budget on top of #986 using the real CLI and a local HTTP fixture. The check catches both a final total of 50,712 and a temporary peak of 50,001 with a final total of 50,000. It also stops on incomplete listings. Is there a supported source for the per-ref limit? AI assisted with the implementation and tests.
