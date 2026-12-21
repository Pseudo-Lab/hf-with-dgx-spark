# Qwen 4로 세 앱을 만들어 본 결과

**원본과 KREW BF16은 세 앱을 만들고 고치는 아홉 번의 요청에서 똑같은 코드를 생성했다.** GB10 한 대에서 모델을 기다린 시간은 1,845.316초에서 220.037초로 줄었다. 첫 토큰과 수정까지 합해 **8.39배**다. 기본 브라우저 검사까지 합치면 1,924.813 → 299.958초로 **6.42배**다. 두 경로 모두 실험 비교 앱만 17개 항목을 모두 통과했다. 모임비 앱의 소수점 처리와 재고 앱의 묶음 계산 오류도 그대로 유지됐다.

[비교 화면](products.html) · [요청별 시간과 토큰 CSV](gb10-01/products/requests.csv) · [집계와 출력 해시](gb10-01/products/summary.json) · [재현 방법](../../experiments/qwen4-products/README.md)

저장소에서 `reports/qwen4-gb10/products.html`을 내려받은 이미지 폴더와 함께 연다. **각 요청의 실측 시간 보기**를 펼치면 원래 나노초 값을 초로 바꾼 표가 나온다. 앱의 이름을 가리고 데스크톱과 모바일 화면을 비교할 수도 있다. 캡처 **안**의 토큰 수와 초는 계산을 시험하려고 입력한 값이다. 모델 응답 시간은 캡처 밖에 따로 표시했다.

[같은 파일로 수정한 결과](product-updates.md) · [입력 36건의 역순 재측정](gb10-01/product-updates/replays.csv)

## 시간과 납품 품질

- 가장 짧은 누적 모델 시간은 **Hibana fast 59.052초**다. 완전히 통과한 앱이 가장 많은 경로는 **KREW Channel4**로 세 개 중 2개다.
- W3는 Channel4보다 0.934초 빨랐지만 완전히 통과한 앱은 0개였다. Channel4는 2개를 완성했다. 둘 다 아홉 번씩 모델을 호출했다.
- Channel4와 Sparkles는 48/51점으로 같다. Channel4는 모임비 앱에서 세 항목을 놓쳤고 Sparkles는 모임비에서 하나, 재고에서 두 개를 놓쳤다. 각각 두 앱과 한 앱이 전부 통과했다. 한 기능의 오류가 여러 항목을 함께 떨어뜨리기도 한다.

| 경로 | 생성 횟수 | 출력 토큰 | 모델 시간(초) | 검사 포함(초) | 기능 / 39 | 사용성 / 12 | 합계 / 51 | 완성 / 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Transformers BF16](gb10-01/products/native/run.json) | 9 | 23,983 | 1,845.316 | 1,924.813 | 35 | 12 | 47 | **1** |
| [KREW BF16](gb10-01/products/bf16/run.json) | 9 | 23,983 | 220.037 | 299.958 | 35 | 12 | 47 | **1** |
| [KREW W3](gb10-01/products/w3/run.json) | 9 | 25,614 | 126.117 | 206.109 | 35 | 10 | 45 | **0** |
| [KREW Channel4](gb10-01/products/channel4/run.json) | 9 | 24,131 | 127.050 | 203.256 | 36 | 12 | 48 | **2** |
| [Sparkles H2 + DFlash2](gb10-01/products/sparkles/run.json) | 8 | 22,803 | 91.461 | 158.736 | 36 | 12 | 48 | **1** |
| [Hibana fast](gb10-01/products/hibana/run.json) | 9 | 21,422 | 59.052 | 190.154 | 18 | 5 | 23 | **0** |

모두 [같은 세 가지 의뢰](../../experiments/qwen4-products/tasks.py)를 받았다. 한국어 HTML 한 파일을 처음 받은 뒤 변경을 요청했다. 변경 직후 한 항목이라도 실패하면 실패 항목의 이름만 돌려주고 한 번 더 고치게 했다. 첫 버전은 14개, 변경·수정판은 17개 항목을 실제 Chrome에서 조작해 평가했다. 최종판은 무조건 마지막 답변이다. 사람이 파일을 수정하거나 가장 잘 된 시도를 골라 교체하지 않았다.

**앱마다 어떤 일이 있었나.** 셀은 차례대로 통과 수와 누적 모델 시간(초)이다. 각 숫자 묶음을 누르면 마지막 판정 원문이 열린다. 두 숫자로 끝나면 변경 직후 통과해 다시 고치지 않았다.

| 경로 | 실험 비교 | 모임비 정산 | 재고 발주 |
|---|---|---|---|
| Transformers BF16 | [13→16→17](gb10-01/products/native/bench/r3/browser/assessment.json) · 608.107 | [5→10→16](gb10-01/products/native/trip/r3/browser/assessment.json) · 619.314 | [14→14→14](gb10-01/products/native/stock/r3/browser/assessment.json) · 617.895 |
| KREW BF16 | [13→16→17](gb10-01/products/bf16/bench/r3/browser/assessment.json) · 74.003 | [5→10→16](gb10-01/products/bf16/trip/r3/browser/assessment.json) · 73.400 | [14→14→14](gb10-01/products/bf16/stock/r3/browser/assessment.json) · 72.634 |
| KREW W3 | [12→14→14](gb10-01/products/w3/bench/r3/browser/assessment.json) · 42.311 | [14→16→16](gb10-01/products/w3/trip/r3/browser/assessment.json) · 42.645 | [12→15→15](gb10-01/products/w3/stock/r3/browser/assessment.json) · 41.161 |
| KREW Channel4 | [13→16→17](gb10-01/products/channel4/bench/r3/browser/assessment.json) · 40.844 | [8→14→14](gb10-01/products/channel4/trip/r3/browser/assessment.json) · 44.555 | [5→15→17](gb10-01/products/channel4/stock/r3/browser/assessment.json) · 41.651 |
| Sparkles H2 + DFlash2 | [14→17](gb10-01/products/sparkles/bench/r2/browser/assessment.json) · 27.330 | [13→14→16](gb10-01/products/sparkles/trip/r3/browser/assessment.json) · 31.023 | [5→7→15](gb10-01/products/sparkles/stock/r3/browser/assessment.json) · 33.108 |
| Hibana fast | [12→13→13](gb10-01/products/hibana/bench/r3/browser/assessment.json) · 26.057 | [1→1→1](gb10-01/products/hibana/trip/r3/browser/assessment.json) · 16.317 | [6→9→9](gb10-01/products/hibana/stock/r3/browser/assessment.json) · 16.678 |

각 경로에서 두 번째 요청부터는 모델이 직접 작성한 소스가 프롬프트에 들어간다. 서로 다른 파일과 요청 횟수의 누적 시간은 이 세 제품에 쓴 비용이다. 같은 코드에서 실행 경로의 속도 효과를 분리할 수 있는 쌍은 원본과 KREW BF16이다.

## 시간을 어디에 썼나

누적 모델 응답과 기본 브라우저 검사는 아홉 번 이하의 요청별로 따로 잰 값을 합했다. **준비**는 각 실행기가 모델을 준비하고 예열을 끝낼 때까지 한 번만 잰 값이다. 미리 변환한 가중치나 파일 검증, 프로세스 시작과 모듈 불러오기는 모두 포함하지 않으므로 처음 설치한 장비의 시작 시간으로 읽을 수 없다. **완성 한 건당**은 실패한 앱에 들인 시간까지 포함한 응답과 검사 합계를 마지막 17항목을 모두 통과한 앱 수로 나눈 값이다.

| 경로 | 준비(초) | 처음 작성(초) | 기능 추가(초) | 재시도 수 · 재시도(초) | 기본 검사(초) | 완성 한 건당(초) |
|---|---:|---:|---:|---:|---:|---:|
| Transformers BF16 | 57.962 | 548.248 | 649.667 | 3회 · 647.401 | 79.497 | 1,924.813 |
| KREW BF16 | 124.320 | 74.819 | 73.967 | 3회 · 71.250 | 79.922 | 299.958 |
| KREW W3 | 56.237 | 44.410 | 41.488 | 3회 · 40.218 | 79.992 | 완성 없음 |
| KREW Channel4 | 22.615 | 42.229 | 42.372 | 3회 · 42.450 | 76.206 | 101.628 |
| Sparkles H2 + DFlash2 | 4.446 | 44.047 | 31.666 | 2회 · 15.748 | 67.275 | 158.736 |
| Hibana fast | 30.178 | 25.563 | 21.164 | 3회 · 12.326 | 131.102 | 완성 없음 |

세 앱을 한 번에 작업하면서 위 준비도 한 번 포함하면 BF16은 **1,982.774 → 424.278초로 4.67배**였다. KREW BF16은 그래프 등 준비에 66.358초가 더 들었다. 마지막 파일을 받기까지 생성·검사·준비 이외의 시간은 위 표에 더하지 않았다. 완성 한 건당 비용은 이 세 과제에 한정되며 다른 작업의 생산량을 예측하지 않는다.

## 같은 초로 표시된 기록을 다시 계산하면

실험 비교 앱의 **기능 추가와 수정이 둘 다 213초로 보인다.** 실제로는 213.393170961초와 213.367098648초이며 차이는 26.072313ms다. 각각 2,764토큰과 2,781토큰을 출력했다. [기능 추가 기록](gb10-01/products/native/bench/r2/tokens.json)과 [수정 기록](gb10-01/products/native/bench/r3/tokens.json)은 입력과 출력의 해시도 다르다.

반대로 [W3 재고 기능 추가](gb10-01/products/w3/stock/r2/response.txt)와 [최종 답변](gb10-01/products/w3/stock/r3/response.txt)은 2,926토큰으로 본문까지 같다. 측정은 13.502299789초와 13.263130128초로 따로 했다. 이미 남아 있던 오류를 수정하지 못한 마지막 시도도 비용에 포함했다.

| 앱 · 요청 | 입력 / 출력 토큰 | 원본 BF16(초) | KREW BF16(초) | 원본 시간 ÷ KREW 시간 |
|---|---:|---:|---:|---:|
| 실험 비교 · 첫 파일 | 673 / 2,318 | 181.346789301 | 26.232829548 | 6.91배 |
| 실험 비교 · 기능 추가 | 3,175 / 2,764 | 213.393170961 | 24.413717962 | 8.74배 |
| 실험 비교 · 수정 | 3,650 / 2,781 | 213.367098648 | 23.356047124 | 9.14배 |
| 모임비 · 첫 파일 | 687 / 2,388 | 183.206943198 | 24.073816957 | 7.61배 |
| 모임비 · 기능 추가 | 3,250 / 2,841 | 218.702866998 | 25.381425729 | 8.62배 |
| 모임비 · 수정 | 3,825 / 2,830 | 217.404168646 | 23.944984503 | 9.08배 |
| 재고 · 첫 파일 | 629 / 2,421 | 183.694298308 | 24.512732442 | 7.49배 |
| 재고 · 기능 추가 | 3,231 / 2,827 | 217.570566314 | 24.171947318 | 9.00배 |
| 재고 · 수정 | 3,699 / 2,813 | 216.629801680 | 23.949123939 | 9.05배 |
| **모든 요청** | **22,819 / 23,983** | **1,845.315704054** | **220.036625522** | **8.39배** |

- 각 호출의 시간을 정수 나노초로 더한 다음 표시할 때만 반올림했다. 아홉 자릿수는 원시 정수값의 단위 변환이다. 측정 정확도를 뜻하지 않는다.
- [독립적인 파일 기록 구간](gb10-01/products/timeline.json)도 확인했다. 각 요청 직전 폴더 생성부터 응답 저장까지의 구간은 위 두 213초 요청에서 각각 213.708222054초와 213.642876393초였다. 첫 요청 시작부터 마지막 브라우저 판정 파일이 기록될 때까지는 원본 1,927.559초, KREW BF16 302.472초였다. 이 구간에는 원문 변환과 저장, 상태 해시 계산, 다음 요청 구성도 들어간다. 마지막 검사 프로세스가 끝나기 전 파일이 기록될 수 있다.
- 첫 토큰까지의 중앙값은 원본 2.752초, KREW BF16 1.281초였다. 실험 비교 첫 요청만 보면 원본 2.225초, KREW BF16 2.658초로 최적화 경로가 오히려 늦게 시작했다. 두 경로에서 첫 답변 전체는 181.347초와 26.233초였다.

## Qwen이 만든 비교 앱에 실제 측정값을 넣어 보니

[별도 브라우저 검사](../../experiments/qwen4-products/measured.py)에서는 여섯 최종판에 같은 실측값 여섯 건을 직접 입력했다. 첫 네 건은 원본 BF16과 KREW BF16의 실험 비교 앱 기능 추가와 수정이다. 끝 두 건은 W3 재고 앱의 동일한 답변이 반복된 두 요청이다. 앞 네 건만 원본과 답변이 같다는 필터를 켰다. 서로 다른 과제의 처리량을 섞은 숫자는 계산 검사용이며 추론 엔진의 성능 비교에 쓰지 않는다.

아래 칸은 **시간·처리량·합계 / 선택한 기준 / 속도비**가 원자료와 맞는지 표시한다. 초는 원시값을 읽을 수 있는지 확인했다. 토큰 수 합계를 시간 합계로 나눈 처리량과 각 행의 속도비는 십진수로 계산한 뒤 소수점 둘째 자리에서 화면과 비교했다. 네 단계 중 마지막 단계는 필터를 푼 뒤 새로고침한 결과다.

| 앱을 만든 모델 | 여섯 건 입력 | 기준 변경 | 필터 적용 | 새로고침 | 화면 |
|---|---|---|---|---|---|
| [Transformers BF16](gb10-01/products/measured/native.json) | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | [실제 화면](gb10-01/products/measured/native.png) |
| [KREW BF16](gb10-01/products/measured/bf16.json) | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | [실제 화면](gb10-01/products/measured/bf16.png) |
| [KREW W3](gb10-01/products/measured/w3.json) | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✗ / ✗ | [실제 화면](gb10-01/products/measured/w3.png) |
| [KREW Channel4](gb10-01/products/measured/channel4.json) | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | [실제 화면](gb10-01/products/measured/channel4.png) |
| [Sparkles H2 + DFlash2](gb10-01/products/measured/sparkles.json) | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | [실제 화면](gb10-01/products/measured/sparkles.png) |
| [Hibana fast](gb10-01/products/measured/hibana.json) | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✗ / ✗ | [실제 화면](gb10-01/products/measured/hibana.png) |

두 213초 기록을 초 단위로 반올림하면 시간 차이가 가려진다. [원본과 같은 BF16 화면](gb10-01/products/measured/bf16.png)에는 원시 초가 모두 남고 처리량은 **12.95와 13.03토큰/초**로 구분된다. 누적 33.80은 이 화면의 여섯 건에 대한 토큰 수 합계 ÷ 시간 합계다.

- **새로고침 후 바뀐 기준.** [W3 관측 기록](gb10-01/products/measured/w3.json)을 보면 기준이 ‘원본 오류 수정’에서 첫 행인 ‘원본 기능 추가’로 돌아간다. ‘KREW BF16 오류 수정’은 시간도 23.356047124초로 같고 처리량도 119.07토큰/초 그대로인데, 선택 기준이 바뀌어 속도비는 **9.14 → 9.19**로 변한다.
- **계산은 통과했지만 표가 어긋난 사례.** [Channel4 코드](gb10-01/products/channel4/bench/r3/response.txt)는 제목만 표에 넣고 자료 행은 표 밖의 `div`에 추가했다. [1,360px 데스크톱 실측](gb10-01/products/columns/channel4.json)에서 처리량 제목은 x=814~1,033px에 있고 첫 행의 실제 값은 x=398~459px에 있다. 초부터 삭제 버튼까지 다섯 열에서 제목 칸과 여섯 행의 해당 칸이 가로로 전혀 겹치지 않는다. 이 결함은 첫 17개 검사항목에 잡히지 않았다. [추가 검사](../../experiments/qwen4-products/columns.py)에서 BF16 두 경로와 W3, Sparkles, Hibana는 일곱 열의 좌우 경계가 모두 1px 이내로 맞았다. 글자 정렬이나 글자 크기의 선호도는 이 방법으로 평가할 수 없다.

| [KREW BF16 실측값](gb10-01/products/measured/bf16.png) | [Channel4 실측값](gb10-01/products/measured/channel4.png) |
|---|---|
| ![여섯 요청을 다시 계산한 BF16 앱](gb10-01/products/measured/bf16.png) | ![자료가 왼쪽으로 쏠린 Channel4 앱](gb10-01/products/measured/channel4.png) |

## Hibana의 1점짜리 정산 앱은 실제로 얼마나 작동했나

Hibana fast는 9개 요청을 59.052초에 마쳤지만 기본 점수는 23/51개였다. 특히 정산 앱에서 **세 버전 모두 ‘추가’ 버튼을 찾지 못했다.** [첫 요청에 명시한 자동화 규약](../../experiments/qwen4-products/tasks.py)은 `#add`다. [제출된 코드](gb10-01/products/hibana/trip/r3/response.txt)의 ID는 `addBtn`이었다. 실험 비교 앱에서는 삭제 버튼의 클래스가 `remove` 대신 `btn-remove`였다. 이런 실패는 다음 동작을 막고 검사 대기 시간도 늘린다.

[추가 진단](../../experiments/qwen4-products/button_check.py)에서는 추가·삭제·삭제 후 복원·기준 삭제 검사 중 하나라도 시간 초과가 난 모든 문서를 다시 열었다. 원래 선택자가 없을 때만 ‘추가’ 또는 해당 행의 ‘삭제’ 버튼을 접근성 이름으로 찾았다. 모델의 HTML과 계산 기준은 바꾸지 않았다. 아래 결과는 사람이 화면의 버튼을 사용하는 상황을 근사하며, **원래 점수와 시도 횟수는 유지**했다. [새 브라우저에서의 전체 기록](gb10-01/products/button-check.json)

| 의뢰 | 버전 | 원래 계약 | 버튼 이름 허용 | 남은 실패 | 화면 |
|---|---|---:|---:|---|---|
| 실험 비교 | 첫 파일 | 12/14 | 14/14 | 없음 | [기존](gb10-01/products/hibana/bench/r1/browser/desktop.png) · [버튼 이름](gb10-01/products/buttons/hibana/bench/r1/desktop.png) |
| 실험 비교 | 기능 추가 | 13/17 | 15/17 | fallback, hold | [기존](gb10-01/products/hibana/bench/r2/browser/desktop.png) · [버튼 이름](gb10-01/products/buttons/hibana/bench/r2/desktop.png) |
| 실험 비교 | 수정 | 13/17 | 16/17 | hold | [기존](gb10-01/products/hibana/bench/r3/browser/desktop.png) · [버튼 이름](gb10-01/products/buttons/hibana/bench/r3/desktop.png) |
| 모임비 | 첫 파일 | 1/14 | 9/14 | add, delete, math, persist, view | [기존](gb10-01/products/hibana/trip/r1/browser/desktop.png) · [버튼 이름](gb10-01/products/buttons/hibana/trip/r1/desktop.png) |
| 모임비 | 기능 추가 | 1/17 | 16/17 | label | [기존](gb10-01/products/hibana/trip/r2/browser/desktop.png) · [버튼 이름](gb10-01/products/buttons/hibana/trip/r2/desktop.png) |
| 모임비 | 수정 | 1/17 | 16/17 | label | [기존](gb10-01/products/hibana/trip/r3/browser/desktop.png) · [버튼 이름](gb10-01/products/buttons/hibana/trip/r3/desktop.png) |

[마지막 정산 앱](gb10-01/products/hibana/trip/r3/response.txt)의 통과 수는 **1개에서 16개**로 달라졌다. 금액과 정산 계산은 버튼을 누를 수 있으면 모두 통과했다. 남은 실패는 참여자 체크박스의 `label for`다. 입력을 라벨 안에 넣었지만 의뢰서가 요구한 방식으로 연결하지 않았다. 반면 첫 정산 앱은 버튼을 눌러도 계산에서 오류가 났다. [실험 비교의 마지막 파일](gb10-01/products/hibana/bench/r3/response.txt)은 **13개에서 16개**로 늘고 기준 선택 복원이 남았다. 이 진단에는 추가 조작 시간을 썼고 자동화 계약을 위반한 사실도 남는다.

[Hibana 실험 비교 앱](gb10-01/products/measured/hibana.json)은 원시 측정값 여섯 건을 입력한 뒤 데이터를 유지했지만 기준을 잃어 W3와 똑같이 **9.14에서 9.19**로 바뀌었다. [코드](gb10-01/products/hibana/bench/r3/response.txt)는 `gb10_base`를 저장한 뒤 새로고침할 때 그 값을 읽지 않는다. [재고 앱](gb10-01/products/hibana/stock/r3/response.txt)에는 목표가 현재 수량보다 낮으면 등록을 막는 조건이 있다. 예를 들어 드립 필터가 16개 있고 목표가 12개인 경우가 여기에 걸려 이후 행과 합계 검사까지 실패했다.

## 사용자가 실제로 만나는 차이

### 같은 합계와 다른 오류

- **모임비 16점 두 가지.** [KREW BF16](gb10-01/products/bf16/trip/r3/response.txt)은 1.25원을 거절해야 하는데 `parseInt`로 1원을 저장한다. [W3](gb10-01/products/w3/trip/r3/response.txt)는 기능 13개를 모두 통과했다. 입력을 `label` 안에 넣어 이름을 붙였지만 명세가 요구한 `for` 연결이 빠져 1점을 잃었다. 이 차이는 실제 금액을 잘못 기록하는 오류와 다르게 해석해야 한다.
- **정산의 나머지 1원.** [첫 BF16 파일](gb10-01/products/bf16/trip/r1/response.txt)은 10,001원·701원·8,201원을 합친 후 한꺼번에 3으로 나눈다. [첫 화면](gb10-01/products/bf16/trip/r1/browser/desktop.png)의 세 순잔액은 −5,600·1,900·3,700원이다. 지출마다 원 단위로 나눠야 하므로 [마지막 화면](gb10-01/products/bf16/trip/r3/browser/desktop.png)처럼 −5,601·1,899·3,702원이 맞다. 첫 파일은 행 안에 표를 한 겹 더 만들어 여러 검사도 한꺼번에 실패했다. 5/14점만으로 실제 작동한 기능 수를 단정할 수 없다.
- **모임비 14점의 원인.** [Channel4의 마지막 파일](gb10-01/products/channel4/trip/r3/response.txt)은 참여자를 A·B·C로만 표시했다. 두 항목이 참여자 이름 검사에서 멈췄고 소수 금액 검사도 실패했다. 변경판의 코드가 마지막 수정에도 그대로 반환됐다.

### 재고를 몇 개 주문하게 되나

현재 2개, 목표 10개, 한 묶음 3개, 낱개당 300원으로 [실제 입력했다](../../experiments/qwen4-products/flows.py). 올림한 **묶음 수는 3, 주문 수량은 9개**다.

| 파일 | 주문 수량 | 금액 | 입고 후 | 원인 |
|---|---:|---:|---:|---|
| [BF16 최종](gb10-01/products/bf16/stock/r3/response.txt) | 3 | 900원 | 5 | 묶음 수를 그대로 낱개 수로 사용 |
| [Channel4 최종](gb10-01/products/channel4/stock/r3/response.txt) | 9 | 2,700원 | 11 | 올림한 묶음 수에 묶음당 수량을 다시 곱함 |

[Channel4 첫 파일](gb10-01/products/channel4/stock/r1/response.txt)은 현재 재고가 목표보다 많으면 물품 등록 자체를 거절해 5/14점이었다. 기능 추가와 수정을 거친 뒤 17/17점이 됐다. [Sparkles](gb10-01/products/sparkles/stock/r3/response.txt)도 낱개 수 계산은 맞지만 `parseInt`로 잘라 입력하는 바람에 목표 2.3개, 묶음 1.25개 같은 입력을 거절하지 못했다. [최종 판정](gb10-01/products/sparkles/stock/r3/browser/assessment.json)에 두 항목이 남았다.

### 모바일에서 삭제할 수 있나

두 최종판 모두 원래의 ‘모바일 페이지에서 가로 스크롤이 없는가’와 다른 16개 항목을 통과했다. 직접 390px 너비에서 각 버튼과 상위 스크롤 영역의 경계를 재니 BF16은 표를 옆으로 밀어야 삭제 버튼이 보였다. Channel4는 3개 모두 너비 안에 들어왔지만 입력창 사이 여백이 커서 세로로 많이 내려가야 했다. 아래 화면의 실험 수치와 161.06토큰/초는 앱 계산을 검사하기 위해 입력한 예시다.

| [KREW BF16](gb10-01/products/bf16/bench/r3/browser/product.html.txt) | [KREW Channel4](gb10-01/products/channel4/bench/r3/browser/product.html.txt) |
|---|---|
| ![BF16 실험 비교의 모바일 캡처](gb10-01/products/bf16/bench/r3/browser/mobile.png) | ![Channel4 실험 비교의 모바일 캡처](gb10-01/products/channel4/bench/r3/browser/mobile.png) |

## 업데이트하고 다시 썼을 때

[추가 실험](../../experiments/qwen4-products/second-pass.md)은 기존 점수와 수정 요청에 반영하지 않았다. 첫 파일에서 세 항목의 이름과 금액을 저장하고 복원하는 데 성공해야 업데이트 검사를 진행했다. **업데이트**는 이 조건을 충족한 앱 중 최종판에서도 값이 맞는 앱 수다. **새 업무**에서는 새 사례 여섯 개를 입력하고 변경·삭제한 뒤 새로고침해 남은 다섯 건을 재검산했다.

| 경로 | 업데이트 통과 / 평가 가능 | 새 업무 / 3 | 기본 17개와 새 업무 동시 통과 / 3 | 파일로 직접 복원 / 3 | 실험 비교에서 가로로 밀기 전 보이는 삭제 버튼 |
|---|---:|---:|---:|---:|---:|
| Transformers BF16 | 1/2 | 2/3 | 1/3 | 3/3 | 0/3 |
| KREW BF16 | 1/2 | 2/3 | 1/3 | 3/3 | 0/3 |
| KREW W3 | 1/3 | 2/3 | 0/3 | 3/3 | 0/3 |
| KREW Channel4 | 1/1 | 3/3 | 2/3 | 2/3 | 3/3 |
| Sparkles H2 + DFlash2 | 1/2 | 3/3 | 1/3 | 3/3 | 0/3 |
| Hibana fast | 1/1 | 0/3 | 0/3 | 0/3 | 확인 불가 |

[업데이트·새 업무 기록](gb10-01/products/continuity.json) · [직접 파일 및 이름 검사 기록](gb10-01/products/direct.json)

- 첫 정산 앱에서 BF16은 표와 계산이 틀려 정식 업데이트 판정 대상이 되지 못했다. [이름만 검사하는 추가 절차](../../experiments/qwen4-products/direct.py)에서 첫 버전으로 저장한 이름이 최종 버전에서 사라졌다. 저장 키가 `split_expenses_v1`에서 `split_expenses_v2`로 바뀌었다. 재고 앱은 예전 저장 항목에 묶음 크기가 없어 그대로 나누면 `NaN`이 된다. 첫 의뢰에는 예전 기록을 새 버전으로 옮겨 달라는 요구가 없었다.
- Channel4 정산 파일은 웹 주소에서 기본 저장 검사를 통과했지만 `file:`로 직접 열면 첫 검사에서 새로고침 뒤 항목을 찾지 못했다. [동일 브라우저에서 새 컨텍스트 14개](gb10-01/products/local-spot.txt)를 돌리자 1회 같은 현상이 발생했다. 실패 시 180ms 후에도 화면과 저장소에 이름이 없었다.
- 새 브라우저를 매번 띄워 파일·웹·1초 기다린 파일 조건을 각각 8번씩, [먼저 저장소를 읽은 경우](gb10-01/products/local-origin.json)와 [읽지 않은 경우](gb10-01/products/local-plain.json)로 나눠 확인했다. 48회 모두 첫 새로고침 뒤 세 이름이 남았다. 이 반복은 최초 실패의 원인을 특정하지 못했다. [MDN의 localStorage 설명](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage#description)도 파일 주소에서 동작이 규정돼 있지 않다고 안내한다. 원래 실패 판정을 유지한다.

## 무엇이 같았고 어디까지 검증했나

생성 시간 측정에는 로짓 저장과 별도 검증을 넣지 않았다. 그 후 실제 요청을 한 번 더 실행했다. 생성 ID가 원래 파일을 만든 실행과 같고 모든 출력 위치에서 전체 어휘 248,320개 중 최댓값을 고르는지, 7종의 마지막 상태 지문이 같은지 검사했다. 그 뒤 다음 표의 기준과 FP32 로짓의 원시 비트 해시까지 대조했다. 외부 엔진 둘은 토큰과 파일을 남겼으며 로짓·캐시를 이렇게 대조하지 않았다.

| 경로 | 기준 | 생성 ID | FP32 로짓 원소 | 마지막 상태 원소 |
|---|---|---:|---:|---:|
| KREW BF16 | Transformers BF16 | 23,983 | 5,955,458,560 | 645,301,280 |
| KREW W3 | 같은 W3의 단일 토큰 실행 | 25,614 | 6,360,468,480 | 674,654,240 |
| KREW Channel4 | 같은 Channel4의 단일 토큰 실행 | 24,131 | 5,992,209,920 | 646,290,720 |

[캡처를 따로 대조한 기록](gb10-01/products/captures.json)에서 데스크톱·모바일 18쌍 중 16쌍의 PNG가 바이트까지 같았다. 2쌍에서 RGB 값이 달랐다. 정산 첫 버전과 기능 추가 버전의 데스크톱 화면은 결제자 선택 상자 오른쪽 아래의 같은 5픽셀에서 각 채널의 차이가 최대 2/255였다. 이 캡처 두 장의 [원본](gb10-01/products/native/trip/r1/browser/desktop.png)과 [최적화 결과](gb10-01/products/bf16/trip/r1/browser/desktop.png)는 보존했다. 입력·출력 ID, HTML과 기능 판정은 일치했다. 달라진 픽셀의 원인은 확인하지 못했다.

## 실행 조건과 한계

[기본 계획](../../experiments/qwen4-products/plan.md) · [명세와 검사 항목](../../experiments/qwen4-products/rubric.py) · [시간 측정 및 검증](../../experiments/qwen4-products/run.py) · [외부 경로](../../experiments/qwen4-products/extra_peer.py) · [실행 중 경고](gb10-01/products/warnings.txt)

- NVIDIA GB10 한 대, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) 텍스트 40층, 한 번에 한 요청, 생각 모드 끔, 탐욕적 생성, 최대 6,144토큰이다. 실행 순서는 KREW BF16, W3, Channel4, Sparkles, 원본 BF16이다. Hibana fast는 별도로 추가했다. 각 경로마다 한 번 모델을 준비하고 별도 입력으로 최대 32토큰을 예열했다.
- 원본은 Transformers의 BF16 구현으로 128개 샤드를 합친 n-gram 표를 CPU 파일에 매핑하고 나머지 모델을 GPU에 배치했다. `causal_conv1d`와 `flash-linear-attention` 관련 연산에 PyTorch 대체 구현 경고가 있었다. 모든 BF16 엔진에 같은 배율을 적용할 수 없다. KREW의 BF16과 W3는 `--spark-1024`, Channel4는 16행까지 검증하는 MTP7 조합을 사용했다. 속도 차이는 전체 추론 경로의 효과다.
- 모델 응답 시간은 ID 준비 후 생성부터 마지막 출력까지다. 외부 경로도 요청마다 엔진 안에서 동기화한 구간을 사용한다. 브라우저 시간은 격리 프로세스를 시작해 기본 검사를 마칠 때까지다. 모델 준비, 추가 진단, 외부 프로세스 간 전송과 별도 검증은 두 합계에서 제외했다. 실제 서비스는 전송·대기·콜드 스타트가 더해질 수 있다.
- 같은 초기 요청에 대한 세 제품의 단일 개발 이력이다. 51개 항목의 상관성이 크고 자동 선택자 계약에 민감하다. 미적 완성도와 사람의 만족도를 점수화하지 않았다. 이 결과만으로 다른 제품·언어·하드웨어의 순위나 세계 최고 성능을 판단할 수 없다.
- 모델이 작성한 프로그램은 검증되지 않은 입력으로 취급한다. 저장소에는 실행되지 않는 텍스트로 실었다. [격리된 브라우저](../../experiments/qwen4-products/browser.sh)에서 가상 데이터로 시험했다. 실제 거래 내역과 개인 정보는 입력하지 않는다.
