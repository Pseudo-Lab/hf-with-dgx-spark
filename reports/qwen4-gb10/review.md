# Qwen 4 실험을 세 사람이 나눠 검토하는 방법

## PR 첫 표와 수치 대조하기

PR #1 브랜치에서 저장소 루트를 연다. Python 3.12 표준 라이브러리만 쓴다. 가중치, GPU, 네트워크는 필요 없다.

```bash
python3 -BES reports/qwen4-gb10/pr_summary.py
python3 -BES reports/qwen4-gb10/verify.py --focus summary --jobs 3
```

1. [첫 명령](pr_summary.py)은 450개 생성 기록을 계측 기록과 문항별로 연결한다. 입력·생성 ID의 해시, 종료 여부, 길이가 맞아야 시간을 합산한다. 전체 로짓은 별도 검증 실행의 해시를 대조한다. **BF16은 두 경로 모두 306개 정답, 2,295.32 → 400.34초**다. 오답과 길이 제한에 도달한 응답도 합계에 포함한다.
2. W3 `ring-mid`의 시간과 로짓은 같은 W3의 기록을 기준으로 검사한다. BF16 대비 정답 변화는 **+28/−24**다. 혼합 PLE 2는 **+44/−21**이다. 둘 다 BF16과 출력이 다르다. [한 전문가의 W4 배율](mx-expert.md)은 입력 1,024행에서 측정했다. [전체 전문가 40층의 W4](mx-routed.md)는 450문항을 생성하면서 전체 로짓을 수집한 시간이다. 세 경로의 생성 ID, 로짓, 캐시를 먼저 대조한다. BF16의 응답 시간에는 로짓 수집이 빠져 있으므로 두 표의 시간을 직접 나누지 않는다.
3. [추론 전에 고른 새 과목 1,000문항](new-subjects.md#새-과목의-정답과-응답-시간)은 별도 표본이다. 네 설정에서 시간 측정 중 생성한 토큰을 검증용 토큰과 맞춘다. 무손실 경로는 원본과 채점, 전체 로짓 및 캐시까지 대조한다. 두 저비트 모델은 맞고 틀린 두 방향을 따로 센다. 과목별 결과와 검정은 두 번째 명령의 `subject_check.py`가 재계산한다.
4. Rust 투영, 긴 프롬프트, HTTP는 별개의 입력과 계측 방식을 쓴다. 첫 명령은 이 부분에 저장된 집계도 읽는다. **두 번째 명령**은 각 실험의 원자료 검사기를 포함한 [요약용 목록](verify.py)을 실행한다. 모든 Git 이력이 있으면 `--git`을 붙여 빌드한 소스도 대조한다. `--list`는 검사 목록만 표시한다. `summary subset`은 전체 검사 중 일부다.

5. [세 앱의 개발과 수정](products.md)은 모든 시도의 응답 파일, 토큰, 브라우저 판정과 시간을 다시 대조한다. 첫 명령에서는 원본과 KREW BF16의 아홉 쌍이 같은 ID·응답·검증 지문인지 확인한다. 두 번째 명령에서는 [실행별 시간표](gb10-01/products/requests.csv)와 입력 변경·저장·복원 결과도 대조한다. 캡처 속 예제 수치는 계산 검사용이다. 실제 모델 시간은 표에서 읽는다.
6. [남은 두 오류의 수리](product-patches.md)는 여섯 경로에서 전체 HTML과 변경분을 각각 제출한 24건이다. [검산기](../../experiments/qwen4-products/audit_patch.py)는 파일 구성·22개 조건·실제 납품 시간을 재계산한다. 원본과 KREW BF16의 네 응답, 저비트 두 경로와 각각의 단일 토큰 기준을 구분한다. [재시작 검사](gb10-01/product-reopen/patch.json)는 이전 합격판을 Chrome 종료 후 다시 열어 편집한 별도 결과다.
7. [새 CLI 프로세스의 세 요청](product-launch.md)은 BF16과 W3에서 검증 폭 세 가지를 순방향·역방향으로 잰 12건이다. [원시 시계](gb10-01/product-launch/launches.csv)에서 세 번째 응답 도착과 종료를 구분하고, [검산기](../../experiments/qwen4-products/audit_launch.py)로 GNU time·36개 시간 측정 응답·18개 별도 로짓 및 캐시 검사를 대조한다.

웹에서 변경 내역이 잘리면 [영역별 파일 목록](#웹에서-생략된-변경-파일-찾기)을 연다. [세 사람이 먼저 볼 검사](#세-사람이-먼저-볼-검사-고르기)는 담당별 명령과 대조할 결과를 안내한다.

> [공개 Basalt 기준으로 410개 대화의 전체 로짓 재검증](basalt.md) · [긴 프롬프트에서 단계별 속도와 출력 비교](context.md)

> [같은 공개 질문에 대한 최신 CUDA Rust 결과와 문항별 변화](public-panel.md)

[프리필과 디코딩의 GPU 시간](kernel-time.md) · [450개 입력의 정답 변화](answer-changes.md) · [전체 모델](stream.md) · [저비트](quantization.md) · [같은 장비에서 비교한 구현](matchup.md) · [원자료](gb10-01) · [전문가와 MTP의 교차 검증](experts-plan.md) · [검사 코드](verify.py) · [검증 도중 틀린 토큰을 넣은 실험](rollback.md)

[같은 450문항에 답한 설정 비교](bloomery.md)에서 전체 속도와 정답 수를 먼저 확인한다. 저장소를 내려받았다면 [compare.html](compare.html)을 브라우저로 열고 [4비트 혼합 모델](blend4.md)까지 33개 중 두 설정을 선택한다. 문항별 정답 변화와 요청 완료 시간의 중앙값, P95, 오답에 쓴 시간까지 대조할 수 있다. 예를 들어 KREW W3와 Bloomery DFlash2는 정답 수가 같아도 서로 다른 60문항에서 한쪽만 정답이다. 같은 대상 가중치에서 다른 토큰을 고르는 원인은 [마지막 입력의 2×2 실험](bloomery.md#마지막-입력-토큰의-계산-경로를-맞춘-실험)에서 따로 확인했다. 화면의 데이터는 [요약표 검사](../../kernels/gb10-qwen4-lowbit/compare_paths.py)에서 원자료와 대조한다.

빠른 비교에서 ‘Rust 투영 세 가지’를 누르면 [Channel4의 재측정](draft-vocab.md)에서 같은 가중치로 실행한 A와 B가 선택된다. 두 번 측정했으므로 문항별 시간의 평균을 사용한다. 450문항 모두 생성 ID와 정오가 같았고, 분당 정답 차이는 +2.39개였다. 같은 문항을 재표집한 95% 구간은 +2.15~+2.64개다. ‘초안 39,840행’은 같은 B와 C를 대조한다. ‘초안 72,480행’은 별도로 반복한 전체 어휘 B2와 D를 비교한다. ‘초안 길이 결정’은 [제안 기준 두 개를 바꾼 비교](draft-horizon.md#초안을-더-계산한-만큼-빨라졌나)다.

## 문항을 바꿔 뽑아도 차이가 남을까

[비교 화면](compare.html)의 ‘문항 구성이 달라져도 차이가 남을까?’을 펼치면 두 설정을 짝지어 구한 차이가 나온다. 차이는 오른쪽 설정에서 왼쪽 설정을 뺀 값이다. 분당 정답은 오답과 첫 토큰 대기를 포함해 모든 요청 시간을 합산하고 맞힌 수를 분 단위 시간으로 나눴다. 개별 문항의 속도를 평균하지 않았다.

| 기준 → 비교 | 정답률 차이 %p | 95% 구간 | 분당 정답 차이 | 95% 구간 |
| --- | ---: | ---: | ---: | ---: |
| Transformers BF16 → KREW 무손실 | 0.00 | 0.00 ~ 0.00 | +37.86 | +34.09 ~ +41.95 |
| KREW W3 → Bloomery DFlash2 | 0.00 | −3.33 ~ +3.33 | −26.46 | −32.24 ~ −20.97 |
| Bloomery 기본 → DFlash2 | −1.78 | −3.56 ~ 0.00 | +9.88 | +7.27 ~ +12.60 |
| KREW Spread4 → Blend4 | −1.11 | −4.22 ~ +1.78 | −5.22 | −9.90 ~ −0.72 |

첫째와 둘째 행은 양쪽 정답 수가 같다. 무손실 모델은 450개 모두 같은 토큰열이었다. W3와 DFlash2는 60개에서 정오가 엇갈렸다. 같은 총점만으로 문항별 동등성을 판단할 수 없는 이유다.

[검사 코드](../../kernels/gb10-qwen4-lowbit/compare_intervals.py)에서 전체 450개 응답을 **350개 묶음**으로 나눴다. 객관식 250문항은 과목별로 나눠 같은 수씩 복원추출했다. 수학 100문항은 원문과 번역문을 한 쌍으로 뽑았다. 모든 설정이 같은 재표본 8,192개를 공유하며 각 언어만 볼 때는 그 언어의 응답만 집계한다. 난수 시드는 74119다. 차이의 2.5, 97.5백분위수를 정렬 순번 사이에서 선형 보간했다.

주어진 문항과 측정 시간을 바탕으로 **두 설정씩** 구간을 계산했다. 여러 설정을 둘러보고 고른 비교 전체에 대한 동시 신뢰구간은 아니다. 다른 장비나 실행 순서의 변동도 반영하지 않는다. 0을 포함한다는 사실만으로 품질이 동등하다고 볼 수 없다. 0으로 고정된 첫 행 역시 다른 질문까지 포괄하는 보증이 아니다.

## 모델을 받기 전에 결과표 확인하기

저장소 루트에서 Python 3.12로 실행한다. 이 명령은 표준 라이브러리만 쓰고 GPU와 네트워크를 사용하지 않는다. 원자료를 고치거나 요약 파일을 덮어쓰지 않는다.

```bash
python3 -BES reports/qwen4-gb10/verify.py
```

전체 Git 이력이 있으면 실행 시점의 소스도 확인할 수 있다. 아래 명령은 빌드 커밋과 소스 해시를 기록한 검사에서 당시에 사용한 파일을 읽는다. 얕게 복제했거나 소스 압축 파일만 있다면 위 명령을 사용한다.

```bash
python3 -BES reports/qwen4-gb10/verify.py --git
```

초기 기준 추적과 GGUF 측정에는 실행별 Git 커밋이 없어 파일 해시를 직접 대조한다. 이때 `benchmark_model.py`에 한해 원본 `115e8dc`와 임시 디렉터리 생성을 옮긴 `8e5726e` 사이의 두 SHA-256만 별도로 연결했다. 나머지 파일과 다른 변경에는 해당하지 않는다. 원자료의 해시는 그대로 두었고 `--git`은 기준 커밋의 원본도 다시 읽는다.

검사기는 실패한 항목을 모두 표시하고 하나라도 실패하면 종료 코드 1을 돌려준다. 예를 들어 `gb10-qwen4-lowbit/matchup.py`가 실패하면 [비교 CSV](gb10-01/matchup.csv)와 각 행의 `record`가 가리키는 측정 파일부터 대조한다. [자동 생성 파일 표시](https://docs.github.com/en/repositories/working-with-files/managing-files/customizing-how-changed-files-appear-on-github)를 적용한 큰 기록도 저장소에서 열어 볼 수 있다.

기존 측정에서 어텐션, 가중치·캐시, 생성 추적, 부위별 민감도, 저비트 검정, 연산자, 외부 모델의 파일 목록, 전체 생성과 공개 질문의 요약치가 서로 맞는지 검사한다. 원본 로그가 실제 장비에서 생성됐다는 증명이나 모든 서술의 검증은 별도의 일이다. 모델 출력과 성능을 직접 확인하려면 다음 재현 실험을 진행한다.

### 검토에 쓸 수 있는 CPU가 여러 개라면

`--jobs 4`는 독립적인 검사를 최대 네 개씩 실행한다. 기본값은 1이다. [동료 PR 세 건의 검토 과정](../../docs/team-review/README.md)과 별도 측정 결과를 확인하는 명령도 있다.

```bash
# 팀의 독립 검증 자료만 검사
python3 -BES reports/qwen4-gb10/verify.py --focus team --jobs 2
# 네 패키지와 Hugging Face 기여 후보
python3 -BES reports/qwen4-gb10/verify.py --git --focus hf --jobs 4
# 전체
python3 -BES reports/qwen4-gb10/verify.py --git --jobs 4
```

프로세스가 끝나는 순서와 관계없이 목록 순서대로 성공과 실패를 표시한다. 첫 실패 뒤에도 나머지를 검사하고 하나라도 실패하면 종료 코드 1을 반환한다. `--list`를 추가하면 실행할 목록만 출력한다. GPU 추론을 동시에 측정하거나 메모리가 빠듯하면 병렬도를 낮춘다. 이 옵션은 저장된 결과를 검토할 때만 쓰며 GPU 커널이나 모델의 처리량에는 적용되지 않는다.

### 웹에서 생략된 변경 파일 찾기

[GitHub의 변경 내역 한도](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits#diff-limits)를 넘은 PR은 웹에서 파일 일부가 보이지 않을 수 있다. [로컬 검토 도구](review_diff.py)는 PR 1번을 시작한 `9499968`부터 현재 `HEAD`까지 Git이 보고한 경로를 하나씩 배정한다. Git 이력이 있는 복제본의 루트에서 실행한다. 작업 중인 수정과 스테이징한 변경은 포함하지 않는다.

```bash
python3 -BES reports/qwen4-gb10/review_diff.py
python3 -BES reports/qwen4-gb10/review_diff.py --contains prefill
python3 -BES reports/qwen4-gb10/review_diff.py --area attention --contains delta
python3 -BES reports/qwen4-gb10/review_diff.py --area decode --contains w3 --page 1 --diff
python3 -BES reports/qwen4-gb10/review_diff.py --area hf --contains benchmark-snapshot --page 1 --diff
```

- 어텐션 담당은 `attention`에서 두 패키지의 구현을 보고 `tests`에서 대응하는 사례를 찾는다.
- 디코더 담당은 `decode`의 저비트·초안 실행 코드와 `studies`의 실험·검산 코드를 본다. 양자화 담당도 이 두 영역에서 `--contains trellis`처럼 경로를 좁힐 수 있다.
- Hugging Face 측에 제안할 수정과 CLI 워크로드는 `hf`, 보고서와 패키지 문서는 `reports`, 측정 원본은 `records`, 빌드한 PTX는 `ptx`, 공통 설정은 `project`에 모인다.

`--area`만 주면 파일 전체를 12개씩 표시하고 `--page`로 한 쪽을 고를 수 있다. `--contains`는 대소문자를 구분하는 부분 문자열이다. `--since`에 지난번 검토한 커밋 ID를 지정하면 그 이후의 차이만 본다. 파일 이동은 삭제와 추가로 나눠 양쪽 경로를 모두 보인다. 분류는 탐색을 돕는 용도다. `verify.py`의 검증 범위는 달라지지 않는다.

### 세 사람이 먼저 볼 검사 고르기

`--focus`는 지정한 주제의 검사만 실행한다. 출력의 `subset`은 그 주제에서 실행한 건수다. 전체 검사는 이 옵션을 빼면 된다. 파일 이름을 직접 입력하거나 추가 패키지를 설치할 필요가 없다. 아래 명령은 저장소 루트에서 실행한다.

| 담당 | 첫 명령 | 먼저 대조할 결과 |
|---|---|---|
| 어텐션과 수치 | `python3 -BES reports/qwen4-gb10/verify.py --focus attention` | QKV와 DeltaNet, 긴 입력의 순서, 희소 어텐션의 부호 있는 0과 남은 행 |
| 디코더와 속도 | `python3 -BES reports/qwen4-gb10/verify.py --focus decode` | 거절한 초안의 상태 복원, 전체 생성 로짓, 공개 입력의 첫 토큰과 처리량, [혼합 전문가의 검증 시간](mixed-decode.md) |
| 양자화와 답변 | `python3 -BES reports/qwen4-gb10/verify.py --focus quality` | [비트 예산과 답변 전환](quantization.md#4비트-한도를-어느-가중치에-적용할까), 같은 가중치의 구현별 일치, 450문항 비교 |

`quality`에는 [복원표 재학습](lane-tables.md#복원표를-처음부터-다시-학습하면)과 [동점 규칙](lane-tables.md#같은-오차로-다른-가중치가-만들어지는-경우) 검사도 포함한다. 저장한 자료를 검토할 때 Rust와 NumPy는 필요 없다. `quality`에서 [3비트 모델의 문항별 변화와 불확실성](trellis-fit.md#비슷한-3비트-예산에서-정답이-바뀐-문항)을 확인한다. 같은 모델에서 변환기만 바꿔 비트가 유지되는지 확인하려면 `loading`으로 [n-gram 전체](packing.md#전체-128개-조각을-변환한-시간)와 [최초 변환](trellis-fit.md#전체-체크포인트로-확인한-최초-변환)을 검산한다.

**같은 저비트 결과를 둘이서 검산하려면** 한 사람은 `--focus quality`를 실행하고, 다른 사람은 저장소를 내려받아 [문항별 비교 화면](quant-choices.html)에서 **BF16과 평균 3비트 비교**를 누른다. [혼합 PLE 2](radix84.md#평균-3비트로-줄인-모델의-답과-속도)의 추가 정답 44개, 놓친 정답 21개, 같은 생성 ID 137개를 [검산 결과](quant-family.json)의 `mix2`와 대조할 수 있다. 같은 화면에서 기존 17개의 보정 p값 0.1006과 [확장 22개](quant-expanded.json)의 0.1302가 함께 보인다. 이때 한국어·영어 수학은 총 200응답이고 검정에 쓰는 원문 단위는 100개다. 앞의 [분당 정답 비교](compare.html)와 달리 여기서 속도는 49·847토큰 입력으로 별도 측정했다.

두 가지 공통 점검은 따로 실행할 수 있다. `loading`은 가중치가 달라져도 생성 ID가 같은 실패 사례부터 수정 뒤의 전수 검사까지 다룬다. `hf`는 `docs`에 등록된 Hugging Face 패치·벤치마크 기록과 재현 도구 자체의 검사를 모은다. 실제 모델이나 CLI를 다시 실행하지 않는다.

```bash
python3 -BES reports/qwen4-gb10/verify.py --focus loading
python3 -BES reports/qwen4-gb10/verify.py --focus hf
python3 -BES reports/qwen4-gb10/verify.py --list --focus hf --git
```

`--list`는 파일과 인수만 보여 준다. 같은 파일도 데이터나 옵션이 다르면 별도 검사다. 일부 주제가 겹치고 긴 실험의 상세 검사는 전체 목록에만 있으므로 부분 검사의 건수를 합쳐 전체 통과로 보고하지 않는다. 전체 이력이 있는 저장소에서는 각 명령에도 `--git`을 붙일 수 있다.

## 독립 재현을 위한 역할 예시

먼저 [원소 두 개를 쓰는 예제](../../docs/verify-buffer)로 출력이 덮어써지는 경우를 확인할 수 있다. CPU에서도 실행된다. 세 사람이 같은 CLI를 쓴다면 각자 `shared`와 `independent` 사례의 판정을 기록해 비교한다.

[Hugging Face 공통 도구의 기여 검토](../../docs/hf-patches.md)에서는 모델 수치, 설치 호환성, 빌더와 배포를 독립적으로 확인한다.

| 맡을 영역 | 먼저 확인할 코드 | 같은 조건에서 확인할 결과 |
| --- | --- | --- |
| 원본과 어텐션 | [기준 모델](../../kernels/gb10-qwen4-lowbit/reference.py), [어텐션](../../kernels/gb10-qwen4-attention/README.md), [경계 입력](../../kernels/gb10-qwen4-lowbit/boundary.py) | 가중치와 버퍼의 비트, 각 위치의 전체 로짓, 거부 후 캐시 상태와 새 요청에서의 초기화 |
| 디코더와 속도 | [검증 블록](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/target.py), [실행 절차](../../kernels/gb10-qwen4-lowbit/STREAM.md) | 초안이 없는 경로와 초안 사용 경로의 생성 ID 및 종료 조건, 첫 토큰 지연, 디코딩 속도, 요청 전체 시간 |
| 양자화와 답변 | [비트 배분](../../kernels/gb10-qwen4-lowbit/plans.py), [채점](../../kernels/gb10-qwen4-lowbit/grading.py), [평가 계획](evaluation-plan.md) | 같은 복원 가중치와의 비트 일치, 원본 모델과의 정오 변화, 종료 전에 잘린 응답 수와 오답에 쓴 시간 |

[W3와 P4의 동시 요청](packed-queue.md)은 세 단계로 검토한다. 원본과 어텐션 담당자는 프롬프트 정순·역순에서 각 캐시가 같은지, 디코더 담당자는 요청 재배정과 최종 토큰까지의 시간을, 양자화 담당자는 같은 파일 안의 로짓 일치와 원본 대비 답변 변화를 확인한다.

- [두 번째 장비에서 실행하기](../../kernels/gb10-qwen4-lowbit/README.md)를 따라 장비마다 별도 디렉터리에 기록한다. `gb10-01`은 한 대에서 나온 결과다. 같은 장비의 세 번 반복은 독립된 세 장비에 해당하지 않는다.
- 원본과 가중치가 달라지는 설정은 두 단계로 검토한다. 먼저 해당 저비트 가중치를 BF16으로 독립 복원하고 압축 경로와 대조한다. 이어서 원본 대비 품질 변화를 계산한다. 첫 번째 검사에 통과해도 두 번째 결과는 달라질 수 있다.
- 디코딩 속도를 비교할 때는 같은 프롬프트 ID, 생성 한도, 생각 모드, 배치, 접두어 재사용 여부와 측정 구간을 대조한다. 다른 모델의 결과는 생성 길이와 종료 사유를 같이 읽는다. 공개 질문에서 빠른 설정을 고른 뒤 같은 질문의 수치만으로 새 입력에서도 더 빠르다고 결론 짓지 않는다.
- 새 장비의 PR에는 커밋과 패키지 버전, 원자료 경로, 검증 명령과 결과, 가장 먼저 달라진 위치를 기록한다. 가중치와 모델 캐시, 계정 정보, 비공개 답안 파일은 로컬에 둔다.

[긴 입력 여섯 건](ranked-suffix.md)에서는 입력 수와 캐시 용량을 먼저 맞춘다. [32K 내적의 반례](index-order.md)를 통과했는지, 표에서 확인한 가속이 설명문에서도 있는지, 첫 토큰까지 걸린 시간을 포함했는지 각각 확인한다.

[DFlux 보정](dflux.md)은 세 사람이 각각 B·C의 점수와 채택 순서, A·C의 전체 시간, 원본 BF16 및 Channel4 기준의 로짓과 최종 캐시를 맡아 확인할 수 있습니다. 초안과 목표 모델 양자화를 분리해서 검토합니다.

## CUDA Rust 패키지 점검

[같은 빌드에서 493개 작업을 검증한 방법](../../docs/hf-patches.md#gb10에서-같은-493개-작업을-세-실행기로-비교하기)을 따라가면 누구나 GPU 없이 세 실행기의 기록을 대조할 수 있다. 실제 재실행은 [사전 검사 도구](../../docs/replay_hf_release.py)로 버전과 커널 파일을 먼저 맞춘다.

[고정한 원본 41개 파일](../../kernels/gb10-qwen4-lowbit/README.md#비교-전-입력-파일-확인)을 로컬에서 다시 읽어 같은 가중치와 호환 토크나이저인지 확인할 수 있다. 실물 검사는 GPU 벤치마크와 시간을 분리한다. 기본 기록 검사는 모델 없이 작은 가상 파일로 누락과 변조를 검사한다.

1. **어텐션 담당**은 [긴 입력과 검증 위치](../../kernels/gb10-qwen4-attention/PREFILL.md)에서 타일 경계, 미래 K·V 접근과 마스크 밖의 비정상 값을 확인한다. [비트 비교 테스트](../../kernels/gb10-qwen4-attention/tests/test_suffix.py)는 같은 CUDA 그래프를 다른 길이로 재생한다.
2. **디코더 담당**은 [실행 가이드](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)에 따라 빌드하고, 생성 ID만 확인한 기록과 전체 로짓·캐시가 있는 검증 기록을 구별한다. 토큰 검증과 프리필 중 각각 어느 경로를 바꿨는지 확인한다.
3. **양자화 담당**은 [초안 전용 투영](../../kernels/gb10-binary-draft/README.md)과 [모델 자체를 압축](trellis-plan.md)한 경우를 구별한다. 같은 정답 수라도 문항별로 달라진 방향과 개수를 별도로 확인한다.

세 사람이 함께 [전문가 행렬 교차 측정](experts-plan.md)과 [후보 길이와 정밀도를 바꾼 실험](wide-plan.md)의 대조군을 구분한다. 두 번째 실험은 프리필 사본이 있으며 지수 복원 코드도 다르다. 후보 정책의 효과는 같은 실험 안의 A와 B로 계산한다.

[커널의 실제 출력이 보존되는지](../../docs/hf-benchmark-output.md)부터 확인한다. 기준 함수가 같은 메모리에 정답을 쓰면 비트 검사만으로는 틀린 커널을 가려내지 못한다. [설치본의 CPU 재현 명령](../../docs/hf-benchmark-output.md#설치된-패키지로-cpu에서-바로-재현하기)은 `python -B docs/reproduce_hf_output.py`다. PyTorch 없이 결과만 보려면 `python3 -BES docs/check_hf_output_records.py`로 480건의 결함 주입 및 정상 대조 기록을 확인하고, 메모리를 함께 쓰는 경우와 분리한 경우를 비교한다.

[HF 벤치마크의 비트 검사](../../docs/hf-benchmark-bits.md)는 네 패키지로 실행한다. 초기 13개와 투영·어휘 선택을 더한 19개의 기록을 분리한다. CLI의 허용오차 검사에서 통과하는 한 단계 차이를 만든 뒤 패치가 이를 잡는지 확인한다. [패키지 기록 검사기](../../docs/check_hf_benchmark.py)는 기본 인수로 39건, `--projections`로 57건을 확인한다. 세 CLI 환경에서 벤치마크 스크립트의 해시와 측정 코드의 커밋을 확인한다. `--git`을 빼면 측정 시점의 소스 대조는 생략한다.

[기본 설정과 묶음 옵션 대조](../../kernels/gb10-qwen4-lowbit/README.md#네-패키지의-cuda-rust-조합으로-확인하기)로 각자의 장치에서 한국어·영어 두 답변을 먼저 검사할 수 있다. `--chat`은 채점 결과를 다시 추론하지 않고 출력 파일만 확인한다. 원본과의 비트 대조에는 같은 절의 별도 모델 카드 검사를 쓴다.

[Hub 형식의 기록을 읽는 검사](../../docs/hf-benchmark-reader.md)는 서로의 GB10 측정 파일을 전달하기 전에 로컬에서 할 수 있다. 파일 형식을 바꿨을 때 같은 기록을 비교한 결과는 `unchanged`여야 한다. 동일한 기록을 두 장치의 독립 결과로 세지 않는다.

같은 소스를 사용했는지는 로컬에서 다음 명령으로 확인할 수 있다. 두 번째 명령에는 빌드 디렉터리, 지정한 Rust 도구 체인과 CUDA `ptxas`가 필요하다. 같은 파일을 다시 만들었다는 사실만으로 GPU에서 같은 출력이나 속도가 보장되지는 않는다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES check_ptx.py
python3 -BES check_ptx.py --build --recompile
```

[허깅페이스 배포 전 검사](../../docs/hf-snapshot.md)는 같은 커밋으로 빌드한 네 패키지를 빈 오프라인 캐시에 넣어 `get_kernel`로 읽는다. 로그인과 업로드가 필요 없다. `--files-only`는 기존 빌드가 있을 때 GPU 없이 해시와 파일 구성을 확인한다.

문서 편집 검증에는 [입력문 재사용 실험](prompt-lookup.md)을 참고하세요. `python -BES lookup_check.py --git`에서 제안한 입력 위치, 거절 경계, 채택한 토큰과 원본 캐시를 대조하고 `python -BES ranked_chart.py --lookup`으로 그림을 확인합니다.

### 32행과 128행 투영을 함께 빌드한 결과

[통합 빌드 e1d6d810](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/e1d6d810b93042b9cd651a1c6d06023aca0f0c40)에서 아래 네 패키지의 테스트 **5,651개**를 실행했다. 모두 통과했다. 여기에는 합성 입력과 인자 거부 시험이 포함된다. [128개 요청의 로짓과 최종 캐시를 검사한 전체 모델 시험](queue128.md#w3-128개-요청에서-qsa와-deltanet을-함께-바꾸기)은 별도 기록이다.

| 패키지 | 통과 |
|---|---:|
| `gb10-qwen4-lowbit` | 4,719 |
| `gb10-binary-draft` | 65 |
| `gb10-qwen4-attention` | 793 |
| `gb10-rmsnorm-gated` | 74 |

처음에는 128행 투영 두 개를 추가하면서 [등록 목록 시험](../../kernels/gb10-qwen4-lowbit/tests/test_int8_panel.py)이 여전히 4개를 기대해 저비트 패키지 4,719개 중 1개가 실패했다. 수정 후에는 32행 투영 4개와 128행 투영 2개의 함수 이름과 순서를 각각 확인한다. 저비트 하위 시험 24개도 통과했고 표의 합에는 더하지 않았다.

`check_ptx.py --build --recompile`로 세 PTX 패키지를 다시 컴파일했다. 16,874,207바이트인 저비트 PTX도 원본과 일치했다. [빌드](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md) 후 프로젝트 루트에서 같은 환경으로 실행한다. [장치 검사](../../kernels/gb10-qwen4-lowbit/device_check.sh)는 대표 커널과 입력을 별도로 고른다. Compute Sanitizer 2025.3.1에서 `memcheck`, `initcheck`, `synccheck`는 장치 오류 0건, `racecheck`는 경합 경고와 오류 모두 0건이었다. `memcheck`에서 CUDA API 반환값 진단을 제외했다. `racecheck`와 `synccheck`는 `--quick`을 사용했다.

```bash
export HF_HUB_OFFLINE=1
for pkg in gb10-qwen4-lowbit gb10-binary-draft gb10-qwen4-attention gb10-rmsnorm-gated
do
    (cd "kernels/$pkg" && python -B -m pytest -q --tb=short tests) || exit 1
done
export LD_LIBRARY_PATH="$(python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).parent/"lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash kernels/gb10-qwen4-lowbit/device_check.sh
```
