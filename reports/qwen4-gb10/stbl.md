# STBLarge의 원본 BF16 가중치와 자동 MTP를 같은 GB10에서 비교하기

[모델 설정](https://github.com/joyzhang14-14/STBLarge/blob/79f14689a4fc690c6599b6942b39e93d89ed3617/stbl/models/qwen4_moe/model.json) · [외부 C API](https://github.com/joyzhang14-14/STBLarge/blob/79f14689a4fc690c6599b6942b39e93d89ed3617/stbl/stbl.h) · [GB10의 공개 비교](community.md) · [정답과 토큰 일치 비교](matchup.md)

STBLarge의 [공개 발표](https://www.reddit.com/r/DGX_Spark/comments/1ylyoxu/510gb_fullprecision_deepseekv41flash1214_on_a/)에는 Qwen4-35B-A3B BF16에서 초당 75.7토큰과 최고 109.3토큰이 나온다. 문항과 측정 구간이 같아야 이 수치를 직접 비교할 수 있다. 같은 Spark에서 입력 ID를 맞추고 종료 토큰을 허용한 단일 요청으로 두 구성을 실행한다.

**같은 450문항에서 STBLarge의 자동 MTP는 분당 정답을 21.22개에서 36.81개로 늘렸다.** 두 설정의 모든 생성 ID가 일치했다. [Transformers와 같은 응답](#첫-토큰-대기까지-포함한-450문항-결과)은 207개다. KREW 무손실은 450개 전부 일치했고 분당 정답은 45.86개였다.

## 가중치와 실행 경로

- [원본 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) 33개 조각과 설정·토크나이저 파일을 포함한 113,670,774,138바이트의 해시를 확인한다. STBLarge의 [F11 형식](https://github.com/joyzhang14-14/STBLarge/blob/79f14689a4fc690c6599b6942b39e93d89ed3617/stbl/core/f11_format.h)은 BF16의 부호와 가수를 보관하고, 지수는 3비트 코드와 예외 목록으로 복원한다. 원래 지수 비트까지 복원하도록 설계됐다. 저비트 손실 양자화 결과와 구분한다.
- 엔진의 변환 도구로 40개 본체 층과 초안 층의 라우팅 전문가를 변환한다. 전문가 파일과 나머지 가중치 변환 파일 46개는 합계 49,430,599,939바이트다. 원본에서 직접 읽는 n-gram 등은 이 크기에 들어 있지 않다. 전체 모델 크기나 최대 메모리 사용량과 다르다.
- 엔진 커밋 `79f14689a4fc`의 소스와 비용 추정 코드를 그대로 사용한다. `sm_121`용으로 빌드하고 각 구성을 별도 프로세스에서 연다. 모델 문맥 한도는 4,096이며 GPU 메모리 여유 설정은 12GiB다. 빌드, 변환, 모델을 여는 시간과 요청 사이의 초기화는 요청 시간에서 제외한다.
- **base**는 한 번에 한 토큰씩 진행한다. **mtp**는 다음 토큰 후보를 최대 7개까지 제안하고 검증 길이를 엔진이 정한다. MTP에서만 출력 헤드 선별이 켜진다. 따라서 두 설정의 차이에는 선별 비용도 포함된다.
- 단일 요청용 [브리지](../../kernels/gb10-qwen4-lowbit/stbl_driver.py)는 토크나이저나 채팅 템플릿을 엔진에 맡기지 않고 ID를 넣는다. 프리필 호출 직전부터 첫 ID가 반환될 때까지가 첫 토큰 시간이다. 처리량은 종료 토큰까지 포함한 ID 수를 전체 생성 시간으로 나눈 값과, 첫 토큰을 제외한 ID 수를 이후 시간으로 나눈 값을 따로 낸다. Python에서 후보와 정답을 대조하고 필요한 상태만 유지하는 비용은 포함한다.

## 비교 기준

공개 입력 24개에는 최대 512토큰, 비공개 450문항에는 기존 태스크별 한도를 적용한다. 첫 문항 64토큰을 전후에 반복해 상태 초기화도 확인한다. 두 구성의 순서는 MTP 다음 기본 경로다. 모든 요청에서 실제 종료, 검증 폭과 승인 수, 정답, 원본과 같은 ID열인지를 기록한다. **주 지표는 450문항에서 첫 토큰을 포함한 분당 정답 수**다. 24개 공개 입력의 처리량은 별도로 본다.

같은 BF16 가중치를 써도 엔진별 합산 순서와 구현에 따라 출력이 달라질 수 있다. C API에 로짓 전체를 요청하면 선별 기능의 동작이 달라진다. 이 비교에서 외부 엔진은 생성 ID와 정답을 검사한다. FP32 로짓이나 캐시의 비트 동등성을 판정하지 않는다.

[격리한 빌드와 변환](../../kernels/gb10-qwen4-lowbit/stbl_build.py) · [실행](../../kernels/gb10-qwen4-lowbit/stbl_run.py) · [기록 검사](../../kernels/gb10-qwen4-lowbit/stbl_check.py) · [입력과 채점 절차](../../kernels/gb10-qwen4-lowbit/peer_eval.py)

## 첫 토큰 대기까지 포함한 450문항 결과

[기본 모드](gb10-01/stbl/base.json) · [자동 MTP](gb10-01/stbl/mtp.json) · [과제별 결과](gb10-01/stbl/summary.csv) · [문항별 비교와 재표집 구간](gb10-01/stbl/comparisons.json) · [공개 24개 입력](gb10-01/stbl/public.csv)

| 실행 경로 | 정답 | 출력 토큰 | 합계 초 | 토큰/초 | 정답/분 | BF16 원본과 같은 응답 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Transformers BF16](answer-time.md) | 306 | 27,589 | 2,295.32 | 12.02 | 8.00 | 450 |
| STBLarge 기본 | 306 | 26,870 | 865.14 | 31.06 | 21.22 | 207 |
| STBLarge 자동 MTP | 306 | 26,870 | 498.76 | 53.87 | 36.81 | 207 |
| [KREW 무손실](answer-time.md) | 306 | 27,589 | 400.34 | 68.91 | 45.86 | 450 |
| [KREW W3](h16-answers.md) | 310 | 29,752 | 264.11 | 112.65 | 70.43 | 144 |
| [KREW Channel4 · 어휘 72,480행](draft-vocab.md) | 313 | 28,011 | 243.26 | 115.15 | 77.20 | 161 |
| [Hibana fast W3](bloomery.md) | 299 | 27,481 | 177.20 | 155.09 | 101.24 | 120 |

STBLarge의 두 모드에서 **450개 응답의 ID열이 전부 일치**했다. 두 모드 모두 시작과 끝에 다시 실행한 64토큰 검사도 통과했다. Transformers BF16과는 243개가 달랐고, 새로 맞힌 19개와 놓친 19개가 상쇄됐다. KMMLU는 12개를 더 맞히고 14개를 놓쳤다. 한국어 수학은 5개와 3개, 영어 수학은 2개와 2개였다. **정답 수가 같아도 같은 답을 냈다고 볼 수 없다.** 이 자료로는 외부 엔진과 원본의 첫 수치 차이가 발생한 연산을 특정할 수 없다.

KREW 무손실의 분당 정답은 STBLarge 자동 MTP의 **1.246배**다. [원본과 같은 FP32 로짓](gb10-01/attn-proj-evaluation/summary.json)을 확인한 범위에서 비교한다. W3와 Channel4는 압축한 가중치를 썼다. Channel4의 시간은 정순과 역순 두 번의 평균이다. 자동 MTP의 분당 정답을 KREW W3로 나눈 값은 0.523배다. 같은 수학 문제의 두 언어를 묶어 350개 단위로 8,192번 재표집한 95% 구간은 0.483~0.566배다. 실측은 STBLarge 설정별 한 차례이므로 이 구간은 문항 구성의 변동만 다룬다.

## 어떤 답변에서 시간이 줄었나

자동 MTP는 제안한 25,699개 중 19,416개(75.55%)를 채택했다. 첫 토큰 이후 검증 라운드 수는 26,420회에서 7,004회로 줄었다. 디코딩은 37.59 → 81.46토큰/초로 빨라졌지만 첫 토큰까지의 대기 중앙값은 343.27 → 367.33ms로 늘었다. 첫 토큰 대기 시간의 합은 162.32 → 174.44초였다.

| 응답 종류 | 건수 | 기본 합계 초 | 자동 MTP 합계 초 | MTP가 빨랐던 건수 |
| --- | ---: | ---: | ---: | ---: |
| KMMLU, 종료까지 2토큰 | 179 | 73.28 | 81.30 | 0 |
| KMMLU, 그 외 | 71 | 73.03 | 52.06 | 71 |
| 한국어 수학 | 100 | 357.28 | 194.79 | 100 |
| 영어 수학 | 100 | 361.55 | 170.61 | 100 |

두 토큰이면 첫 토큰 뒤에 한 개만 남아 여러 토큰을 한 번에 확정할 기회가 없다. 이 분류에는 생성이 끝난 뒤 알 수 있는 길이를 사용했다. 실제 요청에서 두 모드를 골라 합산한 성능으로 제시하지 않는다. 대기와 디코딩을 모두 포함한 전체 분당 정답은 자동 MTP가 기본 모드의 **1.735배**였다.

<details>
<summary>저장한 기록으로 문항별 역전 여부 다시 계산하기</summary>

저장소 루트에서 실행한다.

```python
import json
from collections import defaultdict
from pathlib import Path

folder = Path("reports/qwen4-gb10/gb10-01/stbl")
base, mtp = [json.loads((folder / f"{name}.json").read_bytes()) for name in ("base", "mtp")]
groups = defaultdict(list)
for item, a, b in zip(base["answers"]["results"], base["clocks"], mtp["clocks"], strict=True):
    assert a["ids_sha256"] == b["ids_sha256"]
    assert a["output_sha256"] == b["output_sha256"]
    task = item["task"]
    if task == "kmmlu" and a["output_tokens"] == 2:
        task = "kmmlu-2"
    groups[task].append((a["total_ns"], b["total_ns"]))
for task, times in groups.items():
    print(task, len(times), [sum(t) / 1e9 for t in zip(*times)], sum(a > b for a, b in times))
```

</details>

## 공개 입력과 외부 발표의 측정 경계

[GPUwerk 12개 입력을 두 번씩](public-panel.md) 실행했다. STBLarge는 두 설정 모두 24건 전부 512토큰을 채웠고 서로 같은 ID를 냈다. Transformers와 같은 전체 ID열은 0건이었다. 기본에서 자동 MTP로 바꾸면 첫 토큰 포함 처리량은 36.71 → **62.71토큰/초**, 디코딩은 37.71 → **65.54토큰/초**로 늘었다. 자동 MTP가 24건 모두 빨랐다. 같은 공개 입력에서 [KREW 무손실](public-panel.md)의 전체 처리량은 66.53토큰/초, [Channel4](draft-public.md)는 109.87토큰/초, Hibana fast W3는 164.32토큰/초였다.

STBLarge의 450문항 디코딩 속도는 81.46토큰/초, 공개 24건은 65.54토큰/초다. 채택률도 75.55%와 63.76%로 달랐다. 위 발표의 문항과 측정 방식을 똑같이 재현한 결과로 해석할 수 없다. 단일 요청의 엔진 전체 비교에는 초안 방식, 출력 길이와 호출 비용도 들어 있다. 한 연산의 개선 폭과 [동시 요청 처리량](packed-queue.md)은 별도로 본다.
