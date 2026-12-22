# 같은 앱을 한 번만 고치게 했을 때의 품질과 시간

**원본 Transformers BF16과 KREW BF16은 세 요청에서 같은 코드를 생성했다.** 세 앱을 한 번씩 고치는 데 711.534초와 80.268초가 걸렸다. 생성 시간은 8.86배, 기본·추가 브라우저 검사까지 합친 시간은 6.47배 차이다. 두 경로 모두 기본 항목 40/51개를 통과했고 추가 작업까지 모두 통과한 앱은 1개였다.

[비교 화면에서 수정 전후 보기](products.html#handoff) · [BF16 12쌍의 대응표](gb10-01/product-updates/bf16-pairs.csv) · [기존 9개 입력 역순 재측정](gb10-01/product-updates/replays.csv) · [결과와 해시](gb10-01/product-updates/summary.json) · [실험 계획](../../experiments/qwen4-products/handoff-plan.md)

[처음 세 제품을 개발한 시험](products.md)에서는 모델이 직접 만든 코드를 이어서 고쳐 모델마다 후속 입력과 시도 횟수가 달랐다. 이번에는 모든 실행에 KREW BF16의 첫 버전과 최종판을 똑같이 첨부했다. 모바일에서 보이지 않는 삭제 버튼, 원 단위 미만 정산, 묶음 수와 낱개 수 혼동 등 구체적인 증상을 알려 줬다. 이전 기록을 읽어 재계산하는 기능도 요청했다. 제품당 한 번만 수정할 수 있다. 세 요청의 입력은 각각 6,198·6,311·6,294토큰이다.

## 한 번의 수정으로 해결한 일

기본 항목은 앱당 17개다. 추가 검사는 예전 데이터의 이전과 삭제, 390px에서 옆으로 밀지 않고 삭제한 뒤 재확인, 새 자료 6건의 입력·변경·삭제·복원이다. **완전 통과**는 하나의 앱에서 20개 모두 성공했을 때만 센다. 오류 하나가 연관된 여러 항목에 영향을 줄 수 있다.

| 실행 | 기본 / 51 | 기본 완성 / 3 | 이전 / 3 | 모바일 / 3 | 새 업무 / 3 | 완전 통과 / 3 | 실패→성공 | 성공→실패 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 수정 전 | 47 | 1 | 1 | 2 | 2 | **0** | — | — |
| [Transformers BF16](gb10-01/product-updates/native/run.json) | 40 | 1 | 3 | 2 | 1 | **1** | 3 | 8 |
| [KREW BF16](gb10-01/product-updates/bf16/run.json) | 40 | 1 | 3 | 2 | 1 | **1** | 3 | 8 |
| [KREW W3](gb10-01/product-updates/w3/run.json) | 47 | 1 | 3 | 3 | 1 | **1** | 4 | 2 |
| [KREW Channel4](gb10-01/product-updates/channel4/run.json) | 40 | 1 | 3 | 2 | 1 | **1** | 3 | 8 |
| [Sparkles H2 + DFlash2](gb10-01/product-updates/sparkles/run.json) | 47 | 1 | 3 | 3 | 1 | **1** | 4 | 2 |
| [Hibana fast](gb10-01/product-updates/hibana/run.json) | 46 | 0 | 3 | 3 | 1 | **0** | 3 | 2 |

완전 통과가 가장 많은 경로는 **Transformers BF16 · KREW BF16 · KREW W3 · KREW Channel4 · Sparkles H2 + DFlash2**이고 각각 1개였다.

- **실험 비교에서 생긴 새 결함.** 원본과 KREW BF16은 17개를 통과하던 앱에서 9개만 통과했다. [BF16 코드](gb10-01/product-updates/bf16/bench/response.txt)와 [Channel4 코드](gb10-01/product-updates/channel4/bench/response.txt)는 안내문에서 소수 둘째 자리까지 허용한다고 적고도 한 자리를 넘긴 시간을 거절했다. 정상 입력 6.25초가 사라지면 같은 행을 필요로 하는 추가·삭제·저장·화면 검사도 함께 실패한다. 8개 항목의 손실을 서로 다른 결함 8개로 해석할 수 없다. 아래에 [두 실제 응답 시간을 여러 자릿수로 입력한 결과](#생성된-앱에-같은-두-시간을-다시-입력)를 따로 실었다.
- **정산은 다섯 경로가 모두 고쳤다.** 수정 전에는 1.25원을 거절하지 못했고 이전 버전의 기록을 복원하지 못했다. 다섯 경로에서 두 항목이 모두 회복됐다. [Hibana](gb10-01/product-updates/hibana/trip/response.txt)는 이전 데이터 복원에 성공했으나 `parseInt`로 금액을 읽어 원 미만을 잘라 낸다. 새 업무를 통과해도 이 오류는 남는다.
- **재고 발주에서 공통으로 놓친 것.** [결함 신고](../../experiments/qwen4-products/handoff.py)에 재고 3개, 목표 14개, 묶음 4개, 단가 350원인 사례와 올바른 결과를 제시했다. 여섯 제출물의 `Math.ceil(diff/it.pack)`은 필요한 묶음 수 3을 구한다. 낱개 수 12로 바꾸지 않아 필요한 금액은 4,200원 대신 1,050원, 입고 후 재고는 15개 대신 6개가 된다. [KREW BF16](gb10-01/product-updates/bf16/stock/response.txt)과 [Sparkles](gb10-01/product-updates/sparkles/stock/response.txt)를 포함해 여섯 경로 모두 이전 기록은 읽어 들였다. 이 수치는 수식을 신고 사례에 적용한 결과이며 별도 새 업무 검사는 [다른 품목 여섯 개](../../experiments/qwen4-products/continuity.py)를 입력했다.


## 제품별로 새로 고친 부분과 다시 깨진 부분

아래 표의 항목 이름은 [기본 17개 검사](../../experiments/qwen4-products/rubric.py)와 [추가 3개 검사](../../experiments/qwen4-products/accept_handoff.py)에 대응한다. 실행 이름에서 모델의 답변을, 숫자에서 실제 브라우저 검사 기록을 열 수 있다.

### 실험 비교

[수정 전](gb10-01/product-updates/before/bench/assessment.json)에는 **모바일 삭제** 항목이 실패했다. [추가 판정](gb10-01/product-updates/before/bench/extra.json)

| 수정 경로 | 모델 시간(초) | 기본 / 17 | 새로 통과 | 새로 실패 | 아직 실패 | 추가 검사 실패 |
|---|---:|---:|---|---|---|---|
| [Transformers BF16](gb10-01/product-updates/native/bench/response.txt) | 240.679 | [9](gb10-01/product-updates/native/bench/browser/assessment.json) | 없음 | 정상 입력 · 새 업무 · 삭제 · 데스크톱 · 입력 이름 · 계산 · 저장·복원 · 보기 전환 | 모바일 삭제 | [새 업무 · 모바일 삭제](gb10-01/product-updates/native/bench/browser/extra.json) |
| [KREW BF16](gb10-01/product-updates/bf16/bench/response.txt) | 27.130 | [9](gb10-01/product-updates/bf16/bench/browser/assessment.json) | 없음 | 정상 입력 · 새 업무 · 삭제 · 데스크톱 · 입력 이름 · 계산 · 저장·복원 · 보기 전환 | 모바일 삭제 | [새 업무 · 모바일 삭제](gb10-01/product-updates/bf16/bench/browser/extra.json) |
| [KREW W3](gb10-01/product-updates/w3/bench/response.txt) | 13.570 | [16](gb10-01/product-updates/w3/bench/browser/assessment.json) | 모바일 삭제 | 새 업무 · 계산 | 없음 | [새 업무](gb10-01/product-updates/w3/bench/browser/extra.json) |
| [KREW Channel4](gb10-01/product-updates/channel4/bench/response.txt) | 16.740 | [9](gb10-01/product-updates/channel4/bench/browser/assessment.json) | 없음 | 정상 입력 · 새 업무 · 삭제 · 데스크톱 · 입력 이름 · 계산 · 저장·복원 · 보기 전환 | 모바일 삭제 | [새 업무 · 모바일 삭제](gb10-01/product-updates/channel4/bench/browser/extra.json) |
| [Sparkles H2 + DFlash2](gb10-01/product-updates/sparkles/bench/response.txt) | 16.357 | [16](gb10-01/product-updates/sparkles/bench/browser/assessment.json) | 모바일 삭제 | 새 업무 · 계산 | 없음 | [새 업무](gb10-01/product-updates/sparkles/bench/browser/extra.json) |
| [Hibana fast](gb10-01/product-updates/hibana/bench/response.txt) | 6.426 | [16](gb10-01/product-updates/hibana/bench/browser/assessment.json) | 모바일 삭제 | 새 업무 · 계산 | 없음 | [새 업무](gb10-01/product-updates/hibana/bench/browser/extra.json) |

### 모임비 정산

[수정 전](gb10-01/product-updates/before/trip/assessment.json)에는 **허용 범위 · 이전 기록** 항목이 실패했다. [추가 판정](gb10-01/product-updates/before/trip/extra.json)

| 수정 경로 | 모델 시간(초) | 기본 / 17 | 새로 통과 | 새로 실패 | 아직 실패 | 추가 검사 실패 |
|---|---:|---:|---|---|---|---|
| [Transformers BF16](gb10-01/product-updates/native/trip/response.txt) | 238.937 | [17](gb10-01/product-updates/native/trip/browser/assessment.json) | 허용 범위 · 이전 기록 | 없음 | 없음 | [없음](gb10-01/product-updates/native/trip/browser/extra.json) |
| [KREW BF16](gb10-01/product-updates/bf16/trip/response.txt) | 27.301 | [17](gb10-01/product-updates/bf16/trip/browser/assessment.json) | 허용 범위 · 이전 기록 | 없음 | 없음 | [없음](gb10-01/product-updates/bf16/trip/browser/extra.json) |
| [KREW W3](gb10-01/product-updates/w3/trip/response.txt) | 14.996 | [17](gb10-01/product-updates/w3/trip/browser/assessment.json) | 허용 범위 · 이전 기록 | 없음 | 없음 | [없음](gb10-01/product-updates/w3/trip/browser/extra.json) |
| [KREW Channel4](gb10-01/product-updates/channel4/trip/response.txt) | 16.291 | [17](gb10-01/product-updates/channel4/trip/browser/assessment.json) | 허용 범위 · 이전 기록 | 없음 | 없음 | [없음](gb10-01/product-updates/channel4/trip/browser/extra.json) |
| [Sparkles H2 + DFlash2](gb10-01/product-updates/sparkles/trip/response.txt) | 12.623 | [17](gb10-01/product-updates/sparkles/trip/browser/assessment.json) | 허용 범위 · 이전 기록 | 없음 | 없음 | [없음](gb10-01/product-updates/sparkles/trip/browser/extra.json) |
| [Hibana fast](gb10-01/product-updates/hibana/trip/response.txt) | 6.483 | [16](gb10-01/product-updates/hibana/trip/browser/assessment.json) | 이전 기록 | 없음 | 허용 범위 | [없음](gb10-01/product-updates/hibana/trip/browser/extra.json) |

### 재고 발주

[수정 전](gb10-01/product-updates/before/stock/assessment.json)에는 **이중 입고 방지 · 새 업무 · 이전 기록 · 묶음 계산 · 입고** 항목이 실패했다. [추가 판정](gb10-01/product-updates/before/stock/extra.json)

| 수정 경로 | 모델 시간(초) | 기본 / 17 | 새로 통과 | 새로 실패 | 아직 실패 | 추가 검사 실패 |
|---|---:|---:|---|---|---|---|
| [Transformers BF16](gb10-01/product-updates/native/stock/response.txt) | 231.918 | [14](gb10-01/product-updates/native/stock/browser/assessment.json) | 이전 기록 | 없음 | 이중 입고 방지 · 새 업무 · 묶음 계산 · 입고 | [새 업무](gb10-01/product-updates/native/stock/browser/extra.json) |
| [KREW BF16](gb10-01/product-updates/bf16/stock/response.txt) | 25.837 | [14](gb10-01/product-updates/bf16/stock/browser/assessment.json) | 이전 기록 | 없음 | 이중 입고 방지 · 새 업무 · 묶음 계산 · 입고 | [새 업무](gb10-01/product-updates/bf16/stock/browser/extra.json) |
| [KREW W3](gb10-01/product-updates/w3/stock/response.txt) | 14.848 | [14](gb10-01/product-updates/w3/stock/browser/assessment.json) | 이전 기록 | 없음 | 이중 입고 방지 · 새 업무 · 묶음 계산 · 입고 | [새 업무](gb10-01/product-updates/w3/stock/browser/extra.json) |
| [KREW Channel4](gb10-01/product-updates/channel4/stock/response.txt) | 15.281 | [14](gb10-01/product-updates/channel4/stock/browser/assessment.json) | 이전 기록 | 없음 | 이중 입고 방지 · 새 업무 · 묶음 계산 · 입고 | [새 업무](gb10-01/product-updates/channel4/stock/browser/extra.json) |
| [Sparkles H2 + DFlash2](gb10-01/product-updates/sparkles/stock/response.txt) | 9.304 | [14](gb10-01/product-updates/sparkles/stock/browser/assessment.json) | 이전 기록 | 없음 | 이중 입고 방지 · 새 업무 · 묶음 계산 · 입고 | [새 업무](gb10-01/product-updates/sparkles/stock/browser/extra.json) |
| [Hibana fast](gb10-01/product-updates/hibana/stock/response.txt) | 5.686 | [14](gb10-01/product-updates/hibana/stock/browser/assessment.json) | 이전 기록 | 없음 | 이중 입고 방지 · 새 업무 · 묶음 계산 · 입고 | [새 업무](gb10-01/product-updates/hibana/stock/browser/extra.json) |

## 같은 의뢰를 처리한 비용

세 요청의 누적 모델 시간이 가장 짧은 경로는 Hibana fast 18.595초다. 출력 길이는 모델이 결정한다. **외부 구간**은 호출 직전부터 응답을 회수할 때까지이며 내부 경로는 최종 상태 확인, 외부 엔진은 전달 시간도 포함한다. 외부 구간에 모델 시간을 더하지 않는다. 검사 포함은 모델 시간과 브라우저 검사의 합이다. 준비·별도 검증은 제외했다.

| 경로 | 출력 토큰 | 모델(초) | 외부 구간(초) | 브라우저(초) | 검사 포함(초) | 완전 통과 1건당(초) |
|---|---:|---:|---:|---:|---:|---:|
| Transformers BF16 | 8,739 | 711.534 | 712.600 | 35.565 | 747.098 | 747.098 |
| KREW BF16 | 8,739 | 80.268 | 81.247 | 35.174 | 115.443 | 115.443 |
| KREW W3 | 8,738 | 43.415 | 44.208 | 36.730 | 80.145 | 80.145 |
| KREW Channel4 | 8,835 | 48.312 | 49.151 | 36.459 | 84.771 | 84.771 |
| Sparkles H2 + DFlash2 | 9,715 | 38.283 | 38.298 | 36.905 | 75.188 | 75.188 |
| Hibana fast | 8,872 | 18.595 | 18.604 | 35.828 | 54.423 | 완전 통과 없음 |

## 처음 만든 요청을 역순으로 다시 실행하면

기존 입력을 역순으로 다시 실행했다. 수정 결과 평가와는 별도로 4개 경로마다 9개씩, 총 36건이다. 각 프롬프트에서 첫 출력부터 새로 생성해 첫 실행의 출력 ID와 최종 캐시를 대조했다. 입력에 정답을 주지 않았고 원래 점수나 시간을 교체하지 않았다. 재측정된 BF16 속도비는 **8.38배**였다. 첫 기록은 8.39배였다.

| 경로 | 첫 실행 합계(초) | 역순 실행 합계(초) | 시간 변화 | 요청별 절대 변화율 중앙값 | 최대 |
|---|---:|---:|---:|---:|---:|
| Transformers BF16 | 1,845.315704054 | 1,822.356607338 | -1.24% | 0.88% | 5.56% |
| KREW BF16 | 220.036625522 | 217.346718861 | -1.22% | 0.49% | 7.39% |
| KREW W3 | 126.116751022 | 125.848054634 | -0.21% | 0.28% | 0.49% |
| KREW Channel4 | 127.050478966 | 126.312192531 | -0.58% | 0.44% | 1.34% |

원본 실험 비교 앱에서 두 요청이 초 단위로는 같은 213초였다. 첫 실행의 차이는 26.072313밀리초다. 두 요청의 역순 실행 시간은 각각 210.879282025초와 213.989606498초다. [CSV](gb10-01/product-updates/replays.csv)에 각 요청의 정수 나노초, 첫 토큰 시각까지의 시간, 재실행을 감싼 시간, 출력과 캐시 지문을 보존했다. 로짓 열은 첫 개발 직후 별도 검증의 해시다. 재측정 중에는 로짓을 저장하지 않았다.

| 원래 의뢰 | 원본 BF16 첫 실행(초) | 역순(초) | KREW BF16 첫 실행(초) | 역순(초) | 역순 속도비 |
|---|---:|---:|---:|---:|---:|
| 실험 비교 · 첫 파일 | 181.346789301 | 171.271541886 | 26.232829548 | 24.295052327 | 7.05배 |
| 실험 비교 · 기능 추가 | 213.393170961 | 210.879282025 | 24.413717962 | 24.126302478 | 8.74배 |
| 실험 비교 · 오류 수정 | 213.367098648 | 213.989606498 | 23.356047124 | 23.241168802 | 9.21배 |
| 모임비 정산 · 첫 파일 | 183.206943198 | 176.669731792 | 24.073816957 | 24.152925633 | 7.31배 |
| 모임비 정산 · 기능 추가 | 218.702866998 | 217.084058322 | 25.381425729 | 25.177765966 | 8.62배 |
| 모임비 정산 · 오류 수정 | 217.404168646 | 218.249646845 | 23.944984503 | 23.860640611 | 9.15배 |
| 재고 발주 · 첫 파일 | 183.694298308 | 179.057535804 | 24.512732442 | 24.619581486 | 7.27배 |
| 재고 발주 · 기능 추가 | 217.570566314 | 216.629366024 | 24.171947318 | 24.000794677 | 9.03배 |
| 재고 발주 · 오류 수정 | 216.629801680 | 218.525838142 | 23.949123939 | 23.872486881 | 9.15배 |

## 213초였던 두 응답의 구간별 시간

원본 BF16의 실험 비교 앱에서 어떤 구간이 가까웠는지 나눠 봤다. [측정 코드](../../experiments/qwen4-products/run.py)의 첫 입력 통지를 제외하고 첫 생성 토큰과 마지막 생성 토큰이 전달된 시각을 쓴다. 호출 시작부터 첫 토큰까지, 첫 토큰부터 마지막 토큰까지, 마지막 토큰부터 동기화가 끝날 때까지 세 구간으로 나눴다.

| 측정 | 요청 | 출력 토큰 | 첫 토큰까지(초) | 첫 토큰 이후(초) | 이후 토큰/초 | 종료(초) | 합계(초) |
|---|---|---:|---:|---:|---:|---:|---:|
| [처음](gb10-01/products/native/bench/r2/tokens.json) | 기능 추가 | 2,764 | 2.998915539 | 210.394136189 | 13.1325 | 0.000119233 | 213.393170961 |
| [처음](gb10-01/products/native/bench/r3/tokens.json) | 오류 수정 | 2,781 | 2.976464290 | 210.390540133 | 13.2135 | 0.000094225 | 213.367098648 |
| [역순](gb10-01/product-updates/native/run.json) | 기능 추가 | 2,764 | 2.471351465 | 208.407819359 | 13.2577 | 0.000111201 | 210.879282025 |
| [역순](gb10-01/product-updates/native/run.json) | 오류 수정 | 2,781 | 2.825905242 | 211.163583670 | 13.1651 | 0.000117586 | 213.989606498 |

처음에는 오류 수정에서 17토큰을 더 생성했지만 첫 토큰 이후의 평균 처리량도 더 높았다. 각 구간에서 기능 추가가 더 걸린 시간은 첫 토큰까지 **22.451249ms**, 첫 토큰부터 마지막 토큰까지 3.596056ms, 종료까지 0.025008ms다. 세 값을 합하면 26.072313ms와 일치한다. 요청 순서를 뒤집었을 때 기능 추가 시간에서 오류 수정 시간을 뺀 값은 -3,110.324473ms였다.

이후 처리량의 분자는 출력 토큰 수에서 첫 토큰 한 개를 뺀 값이다. 토큰을 전달받은 시각과 생성 호출의 경계를 비교했다. 이 차이를 특정 커널의 실행 시간이나 지연 원인으로 볼 수 없다.

## 언제 두 시간이 같아 보이나

[대화형 비교에서 소수 자릿수 바꾸기](products.html#clocks) · [실제 입력과 화면 기록](gb10-01/product-updates/precision/measurements.json) · [별도 실험 코드](../../experiments/qwen4-products/precision.py)

서로 다른 질문과 같은 질문을 구분했다. 아래 **기능 추가와 오류 수정 두 열**은 원본 BF16이 실험 비교 앱의 기능을 추가하고 오류를 고친 **서로 다른 요청**이다. 오른쪽 네 열에서는 각 실행 경로의 **같은 요청을 두 번** 실행한 아홉 쌍 중 표시값이 같은 쌍을 셌다. 두 번째 실행은 순서까지 뒤집었다.

| 초의 소수 자릿수 | 기능 추가(초) | 오류 수정(초) | 원본 BF16 | KREW BF16 | W3 | Channel4 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 213 | 213 | 0/9 | 8/9 | 8/9 | 8/9 |
| 1 | 213.4 | 213.4 | 0/9 | 2/9 | 6/9 | 3/9 |
| 2 | 213.39 | 213.37 | 0/9 | 0/9 | 3/9 | 0/9 |
| 3 | 213.393 | 213.367 | 0/9 | 0/9 | 0/9 | 0/9 |
| 9 | 213.393170961 | 213.367098648 | 0/9 | 0/9 | 0/9 | 0/9 |

원시값이 같은 쌍은 전체 36쌍 중 **0쌍**이다. 72개 원시 시간 중 서로 다른 값은 72개였다. 같은 요청을 두 번 실행한 차이가 가장 작은 경우는 KREW W3의 실험 비교 앱 오류 수정였다. 13.962234156초와 13.960823617초로 **1.410539밀리초** 차이다.

KREW BF16의 실험 비교 앱 첫 파일의 생성 시간은 26.232829548초였고, 같은 요청이 역순의 마지막 차례일 때는 24.295052327초였다. 이번에는 두 순서로 한 번씩 측정했다. 순서나 장비 상태의 영향과 일반적인 실행 편차를 분리할 수 없다. 모든 자릿수는 원시 정수 나노초에서 한 번만 반올림했다. 9자리 표시는 측정 정밀도를 보장하지 않는다.

### 생성된 앱에 같은 두 시간을 다시 입력

**처음 만든 최종판**은 각 경로가 처음부터 만든 실험 비교 앱이다. **같은 파일을 고친 판**은 모든 모델에 KREW BF16 코드 두 개를 첨부하고 한 번만 수정을 요청한 결과다. 12개 앱 버전마다 다섯 가지 정밀도로 실제 시간을 넣어 총 60번 검사했다. 버전·자릿수마다 새 브라우저 컨텍스트를 만들었다.

두 행이 모두 나타나고, 두 시간의 값과 각 행의 토큰 수 ÷ 입력 초가 소수 둘째 자리까지 맞아야 한다. 입력 직후와 새로고침 후 모두 이 조건을 만족한 **초의 소수 자릿수**만 나열했다. 예를 들어 0·1·2는 정수 초와 소수 첫째·둘째 자리 입력이 통과했다는 뜻이다. 클릭하면 소수 9자리 입력 직후의 화면을 볼 수 있다.

| 앱을 만든 경로 | 처음 만든 최종판 | 같은 파일을 고친 판 |
|---|---|---|
| Transformers BF16 | [0·1·2·3·9](gb10-01/product-updates/precision/native-before.png) | [0·1](gb10-01/product-updates/precision/native-after.png) |
| KREW BF16 | [0·1·2·3·9](gb10-01/product-updates/precision/bf16-before.png) | [0·1](gb10-01/product-updates/precision/bf16-after.png) |
| KREW W3 | [0·1·2·3·9](gb10-01/product-updates/precision/w3-before.png) | [0·1·2](gb10-01/product-updates/precision/w3-after.png) |
| KREW Channel4 | [0·1·2·3·9](gb10-01/product-updates/precision/channel4-before.png) | [0·1](gb10-01/product-updates/precision/channel4-after.png) |
| Sparkles H2 + DFlash2 | [0·1·2·3·9](gb10-01/product-updates/precision/sparkles-before.png) | [0·1·2](gb10-01/product-updates/precision/sparkles-after.png) |
| Hibana fast | [0·1·2·3·9](gb10-01/product-updates/precision/hibana-before.png) | [0·1·2](gb10-01/product-updates/precision/hibana-after.png) |

첫 개발의 최종판은 30회 모두 통과했고 같은 파일을 인계받아 고친 판은 30회 중 15회 통과했다. 여섯 경로 모두 인수인계 뒤에는 9자리 입력을 받지 못했다. [KREW BF16 첫 개발판](gb10-01/product-updates/precision/bf16-before.png)에서는 2,764토큰과 2,781토큰이 각각 12.95, 13.03토큰/초로 나타났고 새로고침 후에도 그대로였다. [수정판](gb10-01/product-updates/precision/bf16-after.png)에서는 두 건이 모두 거절돼 표가 비었다. 두 행이 213초로 같아 보이는 표시 문제와, 입력 자체가 사라지는 앱 결함을 따로 확인했다.


[첫 명세](../../experiments/qwen4-products/tasks.py)는 양의 소수 초를 허용하고 **처리량**을 소수 둘째 자리까지 표현하도록 했다. 수정 뒤 [BF16](gb10-01/product-updates/bf16/bench/response.txt)은 소수 초의 자릿수가 1을 넘으면 거절하고 [W3](gb10-01/product-updates/w3/bench/response.txt)는 2를 넘으면 거절한다. BF16은 기본 시험의 6.25초도 받지 못한다. W3는 6.25초를 받지만 2.125초와 83.125초를 거절한다. 이 진단으로 앞의 점수를 바꾸지 않았다.

## 두 실험의 BF16 기록을 합쳐 보니

[12쌍 CSV](gb10-01/product-updates/bf16-pairs.csv)에서 각각 한 번씩 처음 측정한 결과를 합했다. 앞의 역순 재측정과 별도 로짓 검산은 더하지 않았다. 브라우저 검사는 처음 개발한 아홉 요청의 기본 검사와 인수인계 세 건의 기본·추가 검사다. 모델을 준비하거나 사람이 결과를 읽는 시간은 포함하지 않았다. 한 앱을 여러 번 수정한 기록도 있으므로 독립 제품 12개를 만든 시간으로 해석할 수 없다.

| 요청 | 출력 토큰 | 원본 BF16(초) | KREW BF16(초) | 속도비 | 원본 + 검사(초) | KREW + 검사(초) | 검사 포함 속도비 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 첫 개발 9건 | 23,983 | 1,845.315704054 | 220.036625522 | 8.386배 | 1,924.813 | 299.958 | 6.417배 |
| 인수인계 3건 | 8,739 | 711.533561982 | 80.268311097 | 8.864배 | 747.098 | 115.443 | 6.472배 |
| 합계 | 32,722 | 2,556.849266036 | 300.304936619 | 8.514배 | 2,671.911 | 415.401 | 6.432배 |

12개 입력에서 두 경로가 낸 응답 본문과 HTML 파일이 각각 일치했다. 별도의 비트 검산에서 총 32,722개 출력 위치의 전체 어휘 점수 8,125,527,040개와 7종의 최종 캐시를 대조했다. [첫 개발 결과](products.md)와 아래 인수인계 결과에 나눠서 기록했다.

### 첫 토큰과 마지막 답변의 차이

모델 생성이 끝날 때까지는 KREW BF16이 **12/12건**에서 더 빨랐다. 첫 토큰까지는 **11/12건**이었다. 예외인 실험 비교 앱의 첫 제작 요청은 2.225302141초에서 2.657877791초로 더 오래 걸렸다. 이 요청도 생성 종료까지는 181.346789301초에서 26.232829548초로 줄었다.

| 측정 구간 | 원본 BF16 합계(초) | KREW BF16 합계(초) | 절약한 시간(초) |
|---|---:|---:|---:|
| 첫 토큰이 전달될 때까지 | 46.054831823 | 19.487099273 | 26.567732550 |
| 첫 토큰부터 호출이 끝날 때까지 | 2,510.794434213 | 280.817837346 | 2,229.976596867 |

절약한 시간 2,256.544329417초 중 **98.82%**가 첫 토큰을 받은 뒤의 구간에 있었다. 긴 출력의 이득을 첫 답변 조각의 대기 시간에 그대로 적용할 수 없다. 두 번째 행은 마지막 토큰이 나온 뒤의 종료 처리까지 포함해 위에서 세 구간으로 나눈 표에서 생성과 종료 구간을 합한 값이다. [두 경로의 시계](../../kernels/gb10-qwen4-lowbit/record.py)는 GPU를 동기화한 뒤 `perf_counter_ns`를 읽는다. 나노초는 기록 단위이며 측정 오차가 1나노초라는 뜻은 아니다.

## 동등성과 적용 범위

새 수정본에 대해 모델 계측과 별도로 다시 실행해 탐욕적 선택, 각 출력 위치에서 248,320개 전체 FP32 로짓의 원시 비트 해시와 7종의 최종 상태를 검증했다. W3와 Channel4는 동일한 압축 가중치에서 초안 없이 한 토큰씩 실행한 것이 기준이다. 서로 다른 가중치끼리의 비트 일치를 뜻하지 않는다.

| 경로 | 기준 | 출력 토큰 | 점수 원소 | 상태 원소 |
|---|---|---:|---:|---:|
| KREW BF16 | Transformers BF16 | 8,739 | 2,170,068,480 | 341,200,480 |
| KREW W3 | W3 단일 토큰 | 8,738 | 2,169,820,160 | 341,188,960 |
| KREW Channel4 | Channel4 단일 토큰 | 8,835 | 2,193,907,200 | 342,212,960 |

첫 개발 9개 요청과 이 수정 3개 요청을 합쳐도 아래의 **각 행 안에서** 동등성을 확인했다. 이는 계측 12회와 독립 검증이 대응되는 횟수다. 역순 재측정의 토큰 수나 검증용 재실행을 중복 합산하지 않았다. 첫 개발 때는 모델에 따라 고칠 코드가 달랐고, 마지막 3개 요청만 모든 경로에서 같은 파일을 받았다.

| 가중치 | 비교한 요청 | 출력 토큰 ID | FP32 로짓 원소 | 최종 캐시 원소 |
|---|---:|---:|---:|---:|
| KREW BF16 | 12 | 32,722 | 8,125,527,040 | 986,501,760 |
| KREW W3 | 12 | 34,352 | 8,530,288,640 | 1,015,843,200 |
| KREW Channel4 | 12 | 32,966 | 8,186,117,120 | 988,503,680 |

Sparkles와 Hibana는 생성 ID와 제출 파일, 브라우저 결과를 보존했다. 두 외부 구현의 로짓·캐시는 비교하지 않았다. 원본 Transformers BF16의 일부 연산에는 PyTorch 대체 구현이 쓰였다. 다른 환경의 속도비로 일반화할 수 없다. 작업 세 개와 첫 개발의 재실행 한 번으로 순위의 안정성이나 답변의 일반적인 우열을 판단할 수 없다. 화면 미감은 자동 채점에 포함하지 않았다.

[입력](../../experiments/qwen4-products/handoff.py) · [생성 및 계측](../../experiments/qwen4-products/run_handoff.py) · [검산 코드](../../experiments/qwen4-products/audit_handoff.py) · [화면별 차이](gb10-01/product-updates/captures.json)

같은 요청을 세 가지 토큰 제안 방식으로 다시 실행한 [코드 입력 검색 결과](code-edits.md), [CUDA Rust 전체 어휘 선택](product-choices.md), 생성 중의 [GPU 에너지](product-energy.md)를 별도로 기록했다. 이 실험들은 첫 개발과 인수인계의 채점 결과를 바꾸지 않는다.
