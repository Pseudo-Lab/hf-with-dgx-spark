# 세 사람이 함께 진행할 Hugging Face 기여 계획

**[huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124)에 `kernels benchmark`가 오답을 통과시키는 검증 정확성 문제를 보고했다.** CPU에서 숫자 두 개로 재현된다. 기준 함수가 커널 출력을 덮는 경우를 막으면서 기존 벤치마크의 출력 조립 방식도 지원하는 수정이 필요하다. 아래에 Transformers 성능 논의와 FlashAttention 4, Qwen-Image VAE를 담당할 사람이 확인할 자료도 모았다.

`junejae` 계정으로 2026년 12월 21일 [영문 재현 코드와 수정 제안](hf-benchmark-issue.md)을 등록했다. 12월 29일 [메인테이너가 명시적으로 동의하기 전까지 PR을 열지 말아 달라고 요청했다](https://github.com/huggingface/kernels/issues/1124#issuecomment-8175086975). 해당 수정 PR은 보류한다. [KREW 자체 커널 게시](hf-krew/README.md)는 Hub에서 조직의 생성 승인을 확인하는 별도 절차다. 프로젝트 PR에는 [팀 기여 수칙](../CONTRIBUTING.md)을 사용한다.

2026년 12월 22일 이슈 본문에 영향 범위를 보강했다. 배포된 `kernels` 패키지 0.12.0~0.19.3의 24개 버전에서 같은 비교 순서를 확인했고 최신 0.19.3에서도 오판을 재현했다. 공개 커뮤니티 벤치마크 파일 59개의 정적 검사에서는 실제로 같은 버퍼를 덮어쓴 사례를 확인하지 못했다. 따라서 영향을 받은 기존 실행·게시 결과의 수는 현재 알 수 없다. 확인된 영향은 벤치마크 검증 결과의 신뢰도에 해당한다.

## 1. 첫 이슈에 필요한 증거

제출 직전 [`main`의 비교 코드](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L512-L520)와 [결과 기록 변경 #1023](https://github.com/huggingface/kernels/pull/1023), [Hub 업로드 변경 #1078](https://github.com/huggingface/kernels/pull/1078)을 확인했다. 열린 이슈와 닫힌 이슈, PR의 본문과 댓글에서 `self.out`, `verify_fn`, `run_benchmark_class`, `benchmark`와 `buffer` 등을 검색했다. 당시 열린 PR 12건 중 검증 실행기 또는 해당 테스트를 바꾸는 건은 없었다. 공개된 범위에서 같은 보고나 수정은 찾지 못했다.

[프로젝트 PR #1](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/1)의 Qwen 4 커널은 출력 버퍼를 재사용한다. 이를 흉내 낸 [의도적으로 틀린 최소 예제](verify-buffer/README.md)는 `[1, 2]`를 쓴다. 기준 함수가 같은 버퍼에 정답 `[1, 1]`을 쓰면 [비교 시점](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L509-L521)에 두 값이 이미 같아진다.

PyTorch 2.14.1 CPU에서 실제 CLI로 다음 아홉 건을 확인했다. [GB10 기록과 재현법](hf-benchmark-output.md)도 있다. 이는 검증 도구에 넣은 인위적 결함이다. 실제 Qwen 4 실행에서 해당 오답이 발생했다는 의미는 아니다.

| 시험 | 0.19.1 | 개발판 `8d5cd42` | 개발판에 [출력 보존 패치](benchmark-snapshot.diff) 적용 |
|---|---|---|---|
| 틀린 출력, 기준 함수가 같은 버퍼 사용 | 잘못 통과 | 잘못 통과 | 거부 |
| 틀린 출력, 기준 함수가 독립 버퍼 사용 | 거부 | 거부 | 거부 |
| 올바른 출력, 같은 버퍼 사용 | 통과 | 통과 | 통과 |

`kernels[benchmark]`와 PyTorch가 설치된 환경에서 아래 명령을 쓴다. CPU용 PyTorch로도 실행된다. 첫 줄을 원본에서 실행하고, 두 번째 줄은 수정한 CLI가 활성화된 별도 환경에서 실행한다.

```bash
python3 -BES docs/verify-buffer/check.py
python3 -BES docs/verify-buffer/check.py --fixed
```

- **제안 범위**는 기준 함수를 호출하기 직전에 출력을 보존하는 것이다. 시간 측정 밖에서 출력 한 벌과 동기화 한 번이 추가된다. 큰 텐서의 추가 메모리 비용도 밝힌다. 허용 오차와 시간 측정 반복문은 유지한다.
- **호환성 확인**에서 첫 복사 패치가 검증 중 출력을 조립하는 공개 예제 네 건을 실패시켜 이슈에 추가했다. [CPU 60건과 GB10 복사 비용](verify-buffer/compat/README.md)을 함께 확인한다. FP32 어휘 128행에서는 127,926,272바이트의 할당이 추가됐고 복사와 동기화 시간 중앙값은 1.16ms였다. 시간 측정 구간에 진입하기 전에 복사본을 해제했다.
- **수정안 비교**에서 [주소 검사와 출력 조립 분리](verify-buffer/choices/README.md)를 같은 추가 대조군 20건에 적용했다. CPU와 GB10에서 원본은 14건, 주소 검사는 17건, 기준 함수를 호출하기 전에 실제 출력을 별도 메서드로 조립하면 20건을 올바르게 판정했다. 마지막 방식은 기존 예제 네 개의 조립 코드를 옮겨야 한다. 기존 코드의 호환성을 우선할지 논의할 때 이 차이를 공유한다.
- **다음 단계**는 [huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124)에서 출력 보존 비용과 수정 범위에 대한 메인테이너의 의견을 확인하는 것이다. [Kernels 기여 지침](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/CONTRIBUTING.md#open-an-issue-first)에 따르면 동의와 추천이 필요하다. 제출 당시 [추천 명단](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/.github/VOUCHED.td)에 `junejae`가 없었다. 이슈에는 AI 사용 내역과 재현 프롬프트를 공개했다. [저장소의 에이전트 지침](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/AGENTS.md)은 사람의 검토와 직접 제출을 요구한다. 동의가 오면 사람이 출력 공유, 부분 겹침, 속성 재할당과 검증 중 출력 조립까지 포함한 회귀 테스트와 수정안을 검토해 제출한다.
- **후속 후보**는 [크기 검사](verify-shape/README.md), [정수 인덱스](verify-indices/README.md), [그래프 재생](hf-benchmark-replay.md), [선택적 비트 비교](hf-benchmark-bits.md)다. 첫 이슈에 묶지 않는다. 이미 수정됐거나 유지보수자가 다른 방향을 택하면 해당 검사를 재현 자료로 남긴다.

### 버그 분류와 후속 답변 확인

이번 보고는 API로 등록해 `bug` 라벨이 자동으로 붙지 않았고 [기존 이슈에서 분류를 요청했다](https://github.com/huggingface/kernels/issues/1124#issuecomment-7917419951). 다음 버그를 보고할 때는 [웹의 Bug Report 양식](https://github.com/huggingface/kernels/issues/new?template=bug_report.yml)을 사용한다. [이 저장소의 양식](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/.github/ISSUE_TEMPLATE/bug_report.yml#L1-L3)은 이슈를 만들 때 `bug`를 붙인다. [GitHub의 양식 설정](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/syntax-for-issue-forms)에 따른 동작이어서 본문에 같은 제목을 써도 적용되지 않는다. [이슈 생성 API](https://docs.github.com/en/rest/issues/issues#create-an-issue)는 저장소에 푸시 권한이 없으면 지정한 라벨을 무시한다.

검토에 참여하는 사람은 [이슈 한 건을 구독](https://docs.github.com/en/subscriptions-and-notifications/concepts/about-notifications)하면 저장소 전체를 구독하지 않아도 새 댓글을 받을 수 있다. 분류 결과는 이슈의 라벨과 변경 이력에서 확인한다. [저장소 웹훅](https://docs.github.com/en/webhooks/types-of-webhooks)은 해당 저장소의 소유자나 관리자가 설정할 수 있다. 라벨 부여와 수정안에 대한 메인테이너의 동의는 별개다.

## 2. 다른 두 기여자의 결과를 어디에 보탤까

[세 PR의 재현 명령과 판정 기준](team-review/README.md)에 최초 코드, 수정본, 별도 GB10 확인 결과를 나눠 기록했다. #2·#4에서 남긴 지적 다섯 건은 수정본을 검증한 뒤 해결 처리했다. #5는 저장된 시간을 다시 집계하고 같은 세 길이를 별도로 측정했다. 장비가 PR 작성자의 것과 다른지는 확인하지 않았다.

### Qwen3.5 GDN · 기존 성능 이슈에 수정 후 결과 추가

[PR #5](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/5)에서 측정한 60개 시간을 다시 집계하면 512·2,048·8,192토큰에서 프리필 단축률은 각각 12.0%, 14.5%, 16.5%다. 이 수치는 11월 30일 빌드의 AutoTrust Decider Mini 9B에 한정된다. harheem이 제보한 [캐시 오류 #51543](https://github.com/huggingface/transformers/issues/51543)은 AzeezIsh의 [수정 PR #51665](https://github.com/huggingface/transformers/pull/51665)로 종료됐다. [성능 이슈 #51544](https://github.com/huggingface/transformers/issues/51544)는 별도로 열려 있다.

[수정 뒤의 별도 실험](team-review/gdn/README.md)에서는 [첫 리뷰](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/5#pullrequestreview-6435946157)의 제안을 반영해 모델이 있는 장치를 동기화하고 측정 시간을 나노초 정수로 남겼다. [Transformers 5.27.1의 매핑](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/hub_kernels.py#L166-L175)은 SM121에 Atlas `7f064fc`를 지정한다. 2026년 12월 21일 [개발 브랜치의 같은 구간](https://github.com/huggingface/transformers/blob/754e1028a570708e15b43873c0e4417910abe262/src/transformers/integrations/hub_kernels.py#L165-L175)도 같은 장치와 리비전을 가리켰다. 실행에는 5.27.1을 썼다. [해당 리비전의 AArch64 빌드](https://huggingface.co/kernels/Atlas-Inference/gdn/tree/7f064fcd95d78738918f1f52894699e6566249c3/build)는 PyTorch 2.10~2.12용이라 별도 환경에 2.12.1+cu130을 설치했다. 각 프로세스에서 준비 실행을 마친 뒤 별도 추적으로 Atlas `_gdn_run` 또는 FLA의 프리필·후속 토큰 함수가 24개 GDN 층에서 호출됐는지 확인했다.

- Atlas 기준 FLA의 시간 단축률을 구했다. 프리필은 512·2,048·8,192토큰 순서로 +16.58%·+17.25%·+17.20%, 고정한 후속 16단계는 +2.80%였다. 두 순서의 수치도 따로 기록했다. [기존 표](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/bbfe91bf3b2b8dfcdbe8455543154d164f87832d/reports/qwen35-gdn-gb10)와 실행 환경이 달라 변화량을 캐시 수정의 효과로 돌리지 않는다.
- 512토큰 뒤 8개를 탐욕 생성했을 때 두 구현이 같은 ID를 낸 경우는 2/2쌍이었다. 같은 접두어에서 마지막 위치의 첫 후보는 26/28건, 전체 로짓은 0/28건이 일치했다. [실제 판정 12건](team-review/gdn/README.md#실제-판정-헤드)의 선택이 달라진 경우는 두 쌍에서 각 0건이었다. 보기별 확률의 최대 절대 차이는 0.010555이었다.
- 다음 제안은 기존 성능 이슈에 **검증한 소스, 실제 호출, 두 순서의 원시 시간과 판정 변화**를 함께 전달하는 것이다. 별도 장비에서 같은 입력을 재현하고 순서·입력과 무관하게 이득이 반복되는지 확인한 후 기본 경로를 논의한다. [Transformers 기여 안내](https://huggingface.co/docs/transformers/en/contributing)를 따른다.

### FlashAttention 4 · 기존 수정이 배포되는 경로 확인

[PR #2](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/2)의 결과표를 CSV에서 재생성했다. 고정 타일 15,120건 중 11,868건이 성공했다. [리뷰](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/2#pullrequestreview-6435988341)에서 그래프 재생 직후 FP64 오차 검사와 알려진 오류 입력 12개의 격리 실행을 제안했다. [수정 후](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/2#pullrequestreview-6437203361) CPU에서 유한한 오답을 거부했고, GB10의 대표 입력에서 고정 타일 6개와 HF·Dao 두 구현 모두 FP64 표본 검사를 통과했다. 이는 [작성자가 네 모드에서 확인한 실행 가능 16,872건](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/1a1801b269798b5cee7ca25a6a3f34ef3f8941fc/reports/flash-attn4-gb10/methods.md#수정한-스크립트의-정확도-검사)과 구분한다.

| 확인할 부분 | HF 저장소 소스 `b18ddc3` | 비교 대상인 Dao `a135446` |
|---|---|---|
| 큰 헤드와 타일 선택 | [기존 기본값](https://github.com/huggingface/kernels-community/blob/b18ddc35c7a74c20316bcb36a1c4e240e51e3d0b/flash-attn4/torch-ext/flash_attn4/interface.py#L317-L341) | [공유 메모리 한도 검사](https://github.com/Dao-AILab/flash-attention/blob/a135446e42dc6af8c8e9047d55ec7632dc09dfe9/flash_attn/cute/config.py#L672-L752)와 병합된 [타일 조정 #2998](https://github.com/Dao-AILab/flash-attention/pull/2998) |
| 출력 공간과 시작점 | [예약 크기](https://github.com/huggingface/kernels-community/blob/b18ddc35c7a74c20316bcb36a1c4e240e51e3d0b/flash-attn4/torch-ext/flash_attn4/flash_fwd.py#L748-L752), [Q 위치 재사용](https://github.com/huggingface/kernels-community/blob/b18ddc35c7a74c20316bcb36a1c4e240e51e3d0b/flash-attn4/torch-ext/flash_attn4/flash_fwd.py#L1079-L1081) | [출력 크기도 반영](https://github.com/Dao-AILab/flash-attention/blob/a135446e42dc6af8c8e9047d55ec7632dc09dfe9/flash_attn/cute/flash_fwd.py#L758)하고 [V 위치부터 재사용](https://github.com/Dao-AILab/flash-attention/blob/a135446e42dc6af8c8e9047d55ec7632dc09dfe9/flash_attn/cute/flash_fwd.py#L1148-L1149) |

검토한 HF 두 파일은 PR #2가 고정한 `4003e9f`와 Git 파일 해시가 같았다. Dao의 위 동작은 [확인한 후속 소스](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/flash_attn/cute/flash_fwd.py#L1148-L1149)에도 있다. [Hub 배포본 검증](team-review/README.md#flashattention-4-배포본을-직접-대조하기)에서도 측정한 v2와 확인한 후속 v2·main 세 빌드에서 위 두 파일이 바이트 단위로 일치했다. 다음 단계는 [커널 저장소](https://huggingface.co/kernels/kernels-community/flash-attn4)의 Dao 동기화 계획을 확인하고 업데이트된 빌드에 기존 GB10 입력과 그래프 재생 검사를 제공하는 것이다. [진행 중인 Dao #3109](https://github.com/Dao-AILab/flash-attention/pull/3109)와도 중복 여부를 확인한다.

[이후의 빌드 갱신 #1445](https://github.com/huggingface/kernels-community/pull/1445)도 확인했다. [`0d37d34`까지의 변경](https://github.com/huggingface/kernels-community/compare/b18ddc35c7a74c20316bcb36a1c4e240e51e3d0b...0d37d3404139f08337764dd6a77ee28be0775de9) 중 `flash-attn4`에서는 `flake.lock`의 `kernel-builder` 리비전만 `9d94750`에서 `8d5cd42`로 올라갔다. 위 두 소스 파일과 확인한 Hub v2·main의 리비전은 그대로였다. 재검증할 때도 PyTorch 빌드 지원과 공유 메모리 처리 변경을 구분한다.

[별도 GB10 측정](team-review/flash/README.md)에서 16조건의 타일 높이를 바꿨을 때, 두 호출 방식의 출력과 LSE가 다섯 시드 모두 HF와 일치한 경우는 16건이었다. 이 중 두 실행 순서에서 모두 빨랐던 조건은 16건이었다. [후속 44조건](team-review/flash/README.md#원본-36조건의-결과와-컴파일-실패-8조건)에서 원본의 컴파일 실패는 8건이었다. 실행된 36건 중 비트 일치는 36건, 두 순서의 속도 기준까지 통과한 경우는 27건이었다. 고정 타일의 K/V 너비가 HF와 같을 때 160/160건, 다를 때 0/300건의 출력이 비트 단위로 일치했다. 이 결과로 전체 환경의 기본 타일을 교체하기에는 근거가 부족하다.

### Qwen-Image VAE · 고정 입력으로 체크포인트 검증

[PR #4](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/4)의 기본 단일 프레임 경로와 일부 모듈만 교체하는 경로를 따로 시험한다. [리뷰의 CPU 재현](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/4#pullrequestreview-6436011494)에서 래핑 후 타일링을 꺼도 복사한 뷰가 이전 설정을 사용했다. 무작위 소형 VAE의 픽셀 최대 절대 차이는 약 0.537이었다. 뷰의 설정까지 맞추자 차이가 사라졌다. 이는 실제 체크포인트의 화질 측정과 구분한다.

[수정 후](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/4#pullrequestreview-6437203970) 같은 CPU 재현 사례에서 타일 호출은 0회였고 원본과 다른 값은 0/3,840개였다. 빌드한 패키지를 GB10에서 확인해 부분 교체의 두 설정 전환과 BF16·FP16 단일 프레임 검사가 모두 통과했다.

[실제 Qwen-Image VAE의 별도 측정](team-review/vae/README.md)에서는 PR #4의 `a6cd938`을 빌드해 GB10에서 확인했다. BF16·FP16과 세 해상도의 인코딩·디코딩 12개 조건이 모두 두 오차 기준을 통과했다. 같은 정밀도의 원본과 비트가 같은 조건은 0개였다. 240회 측정에서 각 경로의 반복 출력은 같았다. 원본 대비 시간 단축률은 61.0~82.5%였다. 영상·학습 등 24건에서 원본으로 위임하는 것을 확인했다. 작은 합성 영상 두 프레임의 디코딩도 별도로 대조했다.

[공개 사진의 추가 복원 실험](team-review/vae/README.md#실제-사진을-인코딩하고-복원했을-때)은 두 정밀도에서 인코더와 디코더를 한쪽씩 바꿔 영향도 따로 확인했다. 두 모듈을 모두 교체했을 때 사진 3장에서 입력 대비 PSNR 변화는 −0.006~+0.017dB였다. 복원 출력 비트가 원본과 같은 조건은 0/6개였다. 이 수치로 사람이 느끼는 화질이나 전체 생성 파이프라인의 품질을 판단할 수는 없다.

[Diffusers 기여 안내](https://huggingface.co/docs/diffusers/en/conceptual/contribution)에 따라 선택적 연동 지점을 논의한다. 반복 일치와 원본 대비 수치 오차를 구분하고, 비트 동등성이 필요한 사용자에게는 원본 경로를 유지한다.

## 3. KREW 커널 배포와 세 사람의 검토

[커뮤니티 지침](https://github.com/huggingface/kernels-community/blob/b18ddc35c7a74c20316bcb36a1c4e240e51e3d0b/CONTRIBUTING.md#which-kernels-are-accepted)은 직접 관리하는 커널을 자체 조직에서 개발하고 해당 조직의 Hub 네임스페이스에 게시하도록 권한다. 첫 후보는 의존성이 작은 [GB10 RMSNormGated](../kernels/gb10-rmsnorm-gated/README.md)다. `huggingface-KREW/gb10-rmsnorm-gated`는 예정 이름이다. [Transformers 연동 검사](hf-snapshot.md#transformers의-rmsnormgated-매핑)처럼 조회 키는 `RMSNormGated`, 실제 레이어는 `RMSNormGatedGB10`으로 고정한다. [Hub 안내](https://huggingface.co/docs/kernels/migration)에 따라 조직의 커널 생성 권한, 공개 범위와 유지보수 담당자를 확인한 후 `kernel` 유형으로 배포한다.

| 순서 | 주 담당 제안 | 다른 두 명이 확인할 것 |
|---|---|---|
| 1 | junejae · 출력 버퍼 이슈와 RMSNormGated | 한 명은 CPU 재현 세 건을 독립 실행하고 다른 한 명은 새 캐시의 GB10에서 로드·폴백·비트 검사를 확인한다. |
| 2 | harheem · GDN 수정 후 재측정 | 두 번째 Spark에서 실행 순서를 바꾸고 다른 한 명은 원시 시간과 판정 결과를 재계산한다. |
| 3 | hjinnkim · FA4 회귀와 VAE 패키지 | 한 명은 HF와 Dao의 리비전을 대조하고 다른 한 명은 그래프 재생 및 VAE의 원본 위임을 확인한다. |

[네 패키지의 배포 전 검사](hf-snapshot.md)와 [전체 모델 재검토](../reports/qwen4-gb10/review.md)를 함께 사용한다. BF16 원본 경로는 같은 입력에서 토큰·로짓과 관련 캐시의 비트가 달라지면 해당 경로의 배포를 보류한다. 저비트 경로는 같은 양자화 값과의 비트 일치를 검사하고, 원본 대비 문항별 정답 변화와 속도를 별도 표에 낸다. 검증되지 않은 파일 직접 매핑은 배포 대상에서 제외한다.
