# KREW 명의로 GB10 커널을 배포할 수 있을까?

**조직에 커널 생성 권한이 승인되면 KREW 명의로 배포할 수 있습니다. 첫 후보는 [gb10-rmsnorm-gated](../../kernels/gb10-rmsnorm-gated/CARD.md)입니다.** 2026년 12월 31일 기준으로 승인은 확인되지 않았습니다. 이번 로컬 빌드는 Nix 샌드박스가 자동 해제돼 실험용으로만 사용했습니다. 공개 전에는 격리된 환경에서 다시 빌드해야 합니다.

[영문 검증 요약](gb10-rmsnorm.md) · [팀 기여 수칙](../../CONTRIBUTING.md) · [파일 검사와 재현 명령](reproduce.md) · [네 패키지의 로딩 검사](../hf-snapshot.md) · [공통 라이브러리 기여 계획](../hf-contribution-strategy.md)

## 권한을 확인하는 순서

1. **소유자**는 [Hugging Face KREW](https://huggingface.co/huggingface-KREW)입니다. 네 패키지의 `build.toml`에 `huggingface-KREW/<패키지명>`과 주 버전 1이 설정돼 있습니다. [공개 커널 목록](https://huggingface.co/api/kernels?author=huggingface-KREW)과 로그인 상태의 조회에서 보이는 KREW 커널은 0개였습니다. 이름이 예약됐거나 사용 가능하다는 보장은 없습니다.
2. **생성 승인**은 [Hub 계정 설정](https://huggingface.co/settings/account)의 **Request Kernels Creation**과 연결됩니다. [공식 안내](https://huggingface.co/docs/kernels/migration)에 따라 승인 대상에 조직 ID가 명시됐는지 확인합니다. 개인 계정만 승인됐다면 같은 논의에서 조직 이름을 명시해 확인합니다.
3. **실제 쓰기**에는 [조직 역할과 리소스 그룹](https://huggingface.co/docs/hub/organizations-security), [인증 수단의 권한](https://huggingface.co/docs/hub/security-tokens)이 모두 맞아야 합니다. 로그인 여부는 `hf auth whoami`로 확인합니다. 기존 저장소의 쓰기 검사로 새 커널 생성 승인을 판단할 수 없습니다. 이 검토에서는 저장소 생성이나 외부 전송을 시도하지 않았습니다.
4. **기본 신뢰 여부**는 별도입니다. [Hub의 신뢰 정책](https://huggingface.co/docs/kernels/kernel-requirements)에 따라 사용자가 직접 검토한 저장소만 명시적으로 허용합니다. 생성 승인 신청에 기본 신뢰 등록이나 Hugging Face의 직접 유지보수를 함께 요청하지 않습니다.

## 공개 디스커션은 어떻게 활용할까?

[공식 빌더가 안내하는 채널](https://github.com/huggingface/kernels/blob/0b0efc1de189b94f41b7f47a4d5e46cd05fd056c/kernel-builder/src/upload.rs#L48-L68)은 [kernels-community/README의 Discussions](https://huggingface.co/spaces/kernels-community/README/discussions)입니다. 같은 조직의 기존 요청을 검색하고, 없다면 [글 한 건](https://huggingface.co/spaces/kernels-community/README/discussions/new)에 아래 내용을 담습니다.

[메인테이너는 모델에서 잰 수치가 요청의 우선순위를 정하는 데 도움이 된다고 설명했습니다](https://huggingface.co/spaces/kernels-community/README/discussions/1#6a13d4a42618a68c464a37d9). 직접 유지하는 커널은 자체 조직에 게시하라고도 권했습니다. 12월 31일 확인한 #1~#84의 제목과 열람 가능한 본문·댓글에서는 KREW의 기존 요청을 찾지 못했습니다.

- 첫 문장에 승인받을 조직 `huggingface-KREW`를 씁니다. [KREW](https://github.com/Hugging-Face-KREW)가 유지하는 [The Smol Training Playbook 한국어판](https://github.com/Hugging-Face-KREW/smol-training-playbook-ko)처럼 확인 가능한 사례 하나를 듭니다. [가짜연구소의 DGX Spark 프로젝트](https://github.com/Pseudo-Lab/hf-with-dgx-spark)를 소개하고 세 명이 직접 유지할 대상을 밝힙니다.
- [빌드 가능한 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3d7f466296f12d84a603170d99658949ce900012/kernels/gb10-rmsnorm-gated), 적용 모델, 기존 연산과의 차이, 검증 범위와 실제 생성 시간을 제시합니다. 영어로 간결하게 쓰고 AI 사용 범위를 공개합니다.
- 질문이 오면 같은 글에 재현 명령과 새 증거를 추가합니다. 단순 독촉, 일괄 멘션, 별도 GitHub 이슈에 중복 요청은 피합니다. 추가 자료가 생기면 후속 글 한 건에 모읍니다.

### 검토자가 실제로 요청한 자료

| 사례 | 관찰과 KREW 적용 |
| --- | --- |
| [tenet-lab #65](https://huggingface.co/spaces/kernels-community/README/discussions/65) · [spdlearn #64](https://huggingface.co/spaces/kernels-community/README/discussions/64) | 조직의 사용처, 소스와 측정 결과를 제시해 승인받았습니다. tenet-lab의 [실제 v1 구성](https://huggingface.co/kernels/tenet-lab/quant-snap-lancet/tree/9ab09d6d78d94c6d64261b88b825f3a273ceb4c8)에서 카드·빌드·벤치마크를 확인했습니다. |
| [실제 워크로드를 추가한 #62](https://huggingface.co/spaces/kernels-community/README/discussions/62) | 첫 질문까지 약 22일이 걸렸습니다. 작성자가 소스, 원저자와의 관계, 실제 학습 결과와 원자료 경로를 보완하고 약 27분 후 [게시 권한을 받았습니다](https://huggingface.co/spaces/kernels-community/README/discussions/62#6b3499dc177618772c345be8). 검토자는 커뮤니티 조직이 직접 호스팅하는 범위도 따로 설명했습니다. |
| [Qwen3.5 GDN #78](https://huggingface.co/spaces/kernels-community/README/discussions/78) · [FlashAttention #73](https://huggingface.co/spaces/kernels-community/README/discussions/73) | 첫 사례는 기존 구현이 지원하지 않는 환경을 설명하고 승인받았습니다. 두 번째에는 기존 배포를 계속 유지하겠다는 답이 왔습니다. KREW의 차별점은 GB10에서 Qwen4의 BF16 반올림을 재현하는 경로입니다. |
| [#72](https://huggingface.co/spaces/kernels-community/README/discussions/72) · [#74](https://huggingface.co/spaces/kernels-community/README/discussions/74) · [#79](https://huggingface.co/spaces/kernels-community/README/discussions/79) · [#81](https://huggingface.co/spaces/kernels-community/README/discussions/81) | 검토자는 소스, eager 비교, 실제 체크포인트, 전체 실행 시간과 메모리, 입력 크기에 따른 변화를 물었습니다. 커널 단독 배율만 제시하면 전체 효과를 판단하기 어렵습니다. |
| [kernels-community/rmsnorm](https://huggingface.co/kernels/kernels-community/rmsnorm/blob/5ff3bec2060e5f6f085c994eaee29dff3b3353ab/README.md) · [SageAttention/sage-blackwell](https://huggingface.co/kernels/SageAttention/sage-blackwell/blob/24033c015ed94f9c44a67fd6c28044717b440e15/README.md) | 전자는 버전·함수·레이어·벤치마크를, 후자는 원본 소스를 명시합니다. KREW 카드에는 양쪽 정보에 실제 입력 예시와 폴백 조건을 더합니다. |

**공개 글을 올리면 빨라질까요?** [12월 공개 글의 시각 기록](discussions.csv)에서 25건 중 21건에 두 검토자 중 한 명이 답했습니다. 답변이 있는 글의 첫 응답 중앙값은 **6.9일**이고 그중 15건이 12월 28일에 몰렸습니다. 비공개 신청만 한 경우의 처리 시간은 알 수 없습니다. 디스커션은 검토자가 필요한 자료를 한곳에서 확인하는 데 유용합니다.

**첫 글에 넣을 가장 중요한 자료는 무엇일까요?** 첫 응답 21건 중 [#62](https://huggingface.co/spaces/kernels-community/README/discussions/62), [#67](https://huggingface.co/spaces/kernels-community/README/discussions/67), [#69](https://huggingface.co/spaces/kernels-community/README/discussions/69), [#70](https://huggingface.co/spaces/kernels-community/README/discussions/70), [#72](https://huggingface.co/spaces/kernels-community/README/discussions/72), [#79](https://huggingface.co/spaces/kernels-community/README/discussions/79), [#81](https://huggingface.co/spaces/kernels-community/README/discussions/81)에서 실제 워크로드나 전체 실행 결과를 물었습니다. 이 일곱 건을 고려해 KREW는 한 연산만 교체한 모델 비교를 먼저 제시합니다. 여러 커널을 동시에 쓴 프로젝트 최고 기록은 이 연산의 효과로 인용하지 않습니다.

<details>
<summary>집계 범위와 한계</summary>

2026년 12월 1일 00시부터 31일 10시 30분까지 UTC 기준으로 Hub의 공개 토론 API에서 #58~#84를 확인했습니다. 본문이 숨겨진 #60과 이미 게시 승인을 받고 기본 신뢰를 문의한 #68은 제외했습니다. 각 글의 시작부터 `sayakpaul` 또는 `danieldk`의 첫 공개 댓글까지를 셌습니다. 댓글에는 승인, 추가 질문, 거절이 모두 들어갑니다. 빈칸 4건은 관측 종료까지 해당 답변이 없었고, 최근 글은 관측 기간이 짧습니다. 승인율이나 예상 처리 기한으로 사용할 수 없습니다.

저장소 루트에서 관측값을 다시 계산할 수 있습니다.

```bash
python3 -IBS - <<'PY'
import csv
from datetime import datetime
from statistics import median

with open("docs/hf-krew/discussions.csv") as f:
    rows = list(csv.DictReader(f))
hours = []
for row in rows:
    if row["first_reviewer_reply_utc"]:
        start = datetime.fromisoformat(row["created_utc"])
        end = datetime.fromisoformat(row["first_reviewer_reply_utc"])
        hours.append((end - start).total_seconds() / 3600)
        assert round(hours[-1], 3) == float(row["hours_to_reply"])
print(len(rows), len(hours), round(median(hours) / 24, 1))
PY
```

</details>

## 첫 게시 후보와 근거

| 패키지 | 공개 전 판정 | 검토할 범위 |
| --- | --- | --- |
| [gb10-rmsnorm-gated](../../kernels/gb10-rmsnorm-gated/CARD.md) | 첫 후보 | `RMSNormGatedGB10`과 `rms_norm_gated_gb10`의 지원 범위를 먼저 보여 줍니다. 폭 128, BF16, sigmoid, 고정된 소프트웨어 조합을 벗어나면 원본 경로를 확인합니다. 기존 실험용 함수까지 동등하다고 설명하지 않습니다. |
| [gb10-qwen4-attention](../../kernels/gb10-qwen4-attention/CARD.md) | 별도 검토 | 선택기·희소 어텐션·캐시별 지원 범위를 나눕니다. CUDA 13.0의 libdevice를 연결한 PTX와 [NVIDIA의 재배포 조건](https://docs.nvidia.com/cuda/archive/13.0.1/eula/index.html)을 확인합니다. |
| [gb10-binary-draft](../../kernels/gb10-binary-draft/CARD.md) | 검증기와 함께 검토 | 후보 점수는 근사입니다. 목표 모델에서 거절·수정 후 토큰과 캐시가 유지되는 예시를 제공합니다. |
| [gb10-qwen4-lowbit](../../kernels/gb10-qwen4-lowbit/CARD.md) | 통합 사례로 검토 | BF16 복원, 저비트 제안, 목표 가중치 양자화를 구분합니다. 다른 패키지의 호환 커밋과 체크포인트 준비 방법을 명시합니다. |

기존 GB10 한 대에서 Qwen4-35B-A3B의 선형 어텐션 30곳에 적용했습니다. [실제 게이트 출력](../../reports/qwen4-gb10/hf-fla.md) 141,312,000개에서 PyTorch와 다른 BF16 비트 패턴은 KREW 0개, 당시 FLA v3 48,455,367개였습니다. 두 융합 구현의 속도 범위는 겹쳤습니다. FLA가 사용한 반올림 방식의 차이로, 정답률 우위를 주장할 근거는 없습니다.

별도의 [전체 생성 실험](../../reports/qwen4-gb10/single.md)에서 이 레이어만 바꾸고 입력별로 12쌍을 비교했습니다. 49·847토큰 입력에서 각각 32토큰을 생성하는 시간의 쌍별 단축률 중앙값은 **1.55%와 1.51%**였습니다. [시간 원자료](../../reports/qwen4-gb10/gb10-01/single/timings.json)와 [게이트 비교 원자료](../../reports/qwen4-gb10/gb10-01/hf-fla/trace.json)를 함께 제시합니다.

### 12월 31일 재측정

같은 장비에서 [재빌드한 커널과 원본을 번갈아 실행](compare.py)했습니다. 40층 모델의 가중치와 입력을 고정하고 두 경로가 각각 여섯 번씩 먼저 실행되도록 했습니다. 예열과 초기 검사는 측정에서 제외했습니다. 두 경로 모두 인과 합성곱과 게이트 델타 규칙에 Transformers의 PyTorch 대체 구현을 썼습니다.

| 입력 | 원본 → KREW 생성 시간 중앙값 | 쌍별 단축률 중앙값 | 빨라진 쌍 | 두 경로의 최대 할당량 |
| --- | ---: | ---: | ---: | ---: |
| 한국어 49토큰 | 2,557.84 → 2,516.84 ms | 1.66% | 11/12 | 66.248 GiB |
| 코드 847토큰 | 3,210.34 → 3,157.35 ms | 1.44% | 12/12 | 66.417 GiB |

[48회 측정](comparison.json)에서 생성 ID 32개가 매번 해당 입력의 원본 기록과 일치했습니다. 한국어 입력 한 쌍에서는 5.25 ms 느렸습니다. 두 경로가 모델과 256 KiB 표를 공유하는 상태에서 요청별 PyTorch CUDA 최대 할당량은 같았습니다. CPU에 매핑한 가중치나 드라이버 할당량까지 포함한 GB10 전체 메모리 사용량은 이 지표로 알 수 없습니다. [재현 명령과 분포](gb10-rmsnorm.md)도 공개합니다.
