# 파일 전체와 변경분으로 같은 두 오류를 고치면

**두 파일을 모두 통과시킨 조합은 11개다. 그중 가장 짧은 시간은 KREW W3 · 변경분의 32.824초였다.** 같은 파일에 한 번만 수정을 요청했다. 응답을 그대로 제출하거나 전체 줄 단위 변경을 기계적으로 적용했다. 사용자가 코드를 받기까지 걸린 시간과 브라우저 검사까지 통과한 시간을 구분했다.

[24개 의뢰의 시간·결과 CSV](gb10-01/product-patches/requests.csv) · [원시 시계 비교 화면](trial-times.html) · [합계·오류·파일 해시](gb10-01/product-patches/summary.json) · [고정한 비교 방식](../../experiments/qwen4-products/patch-plan.md) · [검산 코드](../../experiments/qwen4-products/audit_patch.py)

[인수인계](product-updates.md)에서 KREW BF16이 만든 두 파일을 모든 모델이 받았다. [실험 비교](gb10-01/product-updates/bf16/bench/response.txt)는 6.25초를 받지 못했고 [재고 발주](gb10-01/product-updates/bf16/stock/response.txt)는 4개 묶음 세 개를 3개로 계산했다. 정산 앱은 앞선 20항목을 통과해 이 실험에는 넣지 않았다. 결함을 본 뒤 고른 두 과제의 후속 진단이다.

## 최종 결과와 총 시간

**모두 통과**는 원래 17개, 데이터 이전·모바일 삭제·새 업무 3개와 새 시나리오를 데스크톱·모바일에서 수행한 2개를 합친 22개다. 파일마다 전부 통과해야 성공이다. 한 건이라도 실패하면 두 파일의 납품 시간 순위에서 제외했다. 검사를 할 파일이 없으면 브라우저 검사 비용이 0이므로 실패한 조합의 짧은 시간만으로 비교하기 어렵다.

| 실행 방식 | 파일 구성 / 2 | 실험 비교 / 22 | 재고 / 22 | 모두 통과 / 2 | 모델(초) | 브라우저(초) | 전체(초) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Transformers BF16 · 전체 파일](gb10-01/product-patches/native/run.json) | 2 | 22 | 22 | 2 | 466.883 | 36.225 | 503.649 |
| [Transformers BF16 · 변경분](gb10-01/product-patches/native/run.json) | 2 | 22 | 22 | 2 | 60.954 | 33.456 | 94.647 |
| [KREW BF16 · 전체 파일](gb10-01/product-patches/bf16/run.json) | 2 | 22 | 22 | 2 | 15.017 | 35.286 | 51.520 |
| [KREW BF16 · 변경분](gb10-01/product-patches/bf16/run.json) | 2 | 22 | 22 | 2 | 7.633 | 33.252 | 41.449 |
| [KREW W3 · 전체 파일](gb10-01/product-patches/w3/run.json) | 2 | 22 | 22 | 2 | 8.362 | 29.682 | 38.372 |
| [KREW W3 · 변경분](gb10-01/product-patches/w3/run.json) | 2 | 22 | 22 | 2 | 3.570 | 29.112 | 32.824 |
| [KREW Channel4 · 전체 파일](gb10-01/product-patches/channel4/run.json) | 2 | 22 | 22 | 2 | 11.321 | 32.700 | 44.381 |
| [KREW Channel4 · 변경분](gb10-01/product-patches/channel4/run.json) | 2 | 22 | 22 | 2 | 4.365 | 32.850 | 37.538 |
| [Sparkles H2 + DFlash2 · 전체 파일](gb10-01/product-patches/sparkles/run.json) | 2 | 22 | 22 | 2 | 16.941 | 33.771 | 50.734 |
| [Sparkles H2 + DFlash2 · 변경분](gb10-01/product-patches/sparkles/run.json) | 2 | 22 | 22 | 2 | 4.118 | 33.132 | 37.269 |
| [Hibana fast · 전체 파일](gb10-01/product-patches/hibana/run.json) | 2 | 22 | 16 | 1 | 9.695 | 29.841 | 39.555 |
| [Hibana fast · 변경분](gb10-01/product-patches/hibana/run.json) | 2 | 22 | 22 | 2 | 1.849 | 33.205 | 35.066 |

전체 시간은 각 결함에 대한 요청 작성 시작부터 입력 인코딩, 생성, 응답 복원·저장, 파일 구성과 브라우저 검사를 마치고 결과를 확인할 때까지의 합이다. 이미 준비된 모델에 요청했다. 가중치 준비·예열, 사람의 대기 시간과 별도 비트 검산은 제외했다. 한 모델이 작성한 파일이 다른 모델보다 짧을 수 있고 버전마다 검사가 멈추는 위치도 다르다.

## 바뀐 줄만 받았을 때 줄어든 일과 추가된 비용

| 모델 | 전체 출력 토큰 | 변경분 토큰 | 변경분 적용(ms) | 모델 시간 비 | 전체 시간 비 | 두 형식 모두 통과 |
|---|---:|---:|---:|---:|---:|---:|
| Transformers BF16 | 5,788 | 681 | 0.192 | 7.660배 | 5.321배 | 성공 |
| KREW BF16 | 5,788 | 681 | 0.259 | 1.967배 | 1.243배 | 성공 |
| KREW W3 | 5,799 | 558 | 0.194 | 2.342배 | 1.169배 | 성공 |
| KREW Channel4 | 5,788 | 556 | 0.211 | 2.594배 | 1.182배 | 성공 |
| Sparkles H2 + DFlash2 | 5,809 | 747 | 0.239 | 4.113배 | 1.361배 | 성공 |
| Hibana fast | 5,752 | 343 | 0.206 | 5.243배 | 비교 제외 | 실패 |

시간 비는 전체 파일 방식의 시간 ÷ 변경분 방식의 시간이다. 변경분의 적용에는 교체 위치의 유일성, 겹침 여부와 문서 경계 검사도 포함했다. 모든 모델이 같은 결함 설명, 기존 파일과 동일한 6,144토큰 한도를 받았다. 제출 방법 문단과 그에 필요한 출력 길이는 다르다. 이 차이를 커널의 속도비로 쓸 수 없다.

## 동일한 출력을 만드는 BF16 경로의 시간

| 수정 방식 | 앱 | 입력 토큰 | 출력 토큰 | 원본 BF16(초) | KREW BF16(초) | 생성 시간 비 |
|---|---:|---:|---:|---:|---:|---:|
| 전체 파일 | 실험 비교 | 3,239 | 2,907 | 236.398815486 | 9.148143350 | 25.841배 |
| 전체 파일 | 재고 발주 | 3,167 | 2,881 | 230.484286349 | 5.868812362 | 39.273배 |
| 변경분 | 실험 비교 | 3,341 | 565 | 47.049493144 | 5.010005282 | 9.391배 |
| 변경분 | 재고 발주 | 3,269 | 116 | 13.904031685 | 2.623392671 | 5.300배 |

- 전체 파일의 같은 응답 두 건에서 원본 → KREW BF16의 모델 시간은 466.883 → 15.017초로 31.090배였다. 양쪽의 전체 시간은 503.649초와 51.520초였다.
- 변경분의 같은 응답 두 건에서 원본 → KREW BF16의 모델 시간은 60.954 → 7.633초로 7.985배였다. 양쪽의 전체 시간은 94.647초와 41.449초였다.

세 KREW 설정에 같은 코드 입력 검색 기능을 켰다. 원본 Transformers BF16에는 일부 연산의 PyTorch 대체 구현이 사용됐다. 이 차이는 전체 실행 경로에서 관측했다.

## 검사 실패를 포함해 원문과 적용 결과 확인

제출 원문은 수정하지 않았다. 변경분은 이전 텍스트를 한 줄 이상 지정하고 새 텍스트로 교체하는 형식이다. 원문에서 같은 범위가 두 곳 이상 발견되거나 변경 범위가 겹치면 적용하지 않았다. 파일을 구성하지 못하면 0점이다. 남은 실패 항목은 [기본 검사](../../experiments/qwen4-products/rubric.py), [업데이트 후 동작](../../experiments/qwen4-products/accept_handoff.py), [추가 시나리오](../../experiments/qwen4-products/accept_patch.py)에서 확인할 수 있다.

### 실험 비교

| 실행 · 응답 원문 | 적용 파일 | 기본 + 추가 | 데스크톱 | 모바일 | 남은 실패 |
|---|---:|---:|---:|---:|---:|
| [Transformers BF16 · 전체 파일](gb10-01/product-patches/native/bench/file/response.txt) | [소스](gb10-01/product-patches/native/bench/file/candidate.txt) | [17+3](gb10-01/product-patches/native/bench/file/browser/assessment.json) | [성공](gb10-01/product-patches/native/bench/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/native/bench/file/browser/mobile-ticket.png) | 없음 |
| [Transformers BF16 · 변경분](gb10-01/product-patches/native/bench/patch/response.txt) | [소스](gb10-01/product-patches/native/bench/patch/candidate.txt) | [17+3](gb10-01/product-patches/native/bench/patch/browser/assessment.json) | [성공](gb10-01/product-patches/native/bench/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/native/bench/patch/browser/mobile-ticket.png) | 없음 |
| [KREW BF16 · 전체 파일](gb10-01/product-patches/bf16/bench/file/response.txt) | [소스](gb10-01/product-patches/bf16/bench/file/candidate.txt) | [17+3](gb10-01/product-patches/bf16/bench/file/browser/assessment.json) | [성공](gb10-01/product-patches/bf16/bench/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/bf16/bench/file/browser/mobile-ticket.png) | 없음 |
| [KREW BF16 · 변경분](gb10-01/product-patches/bf16/bench/patch/response.txt) | [소스](gb10-01/product-patches/bf16/bench/patch/candidate.txt) | [17+3](gb10-01/product-patches/bf16/bench/patch/browser/assessment.json) | [성공](gb10-01/product-patches/bf16/bench/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/bf16/bench/patch/browser/mobile-ticket.png) | 없음 |
| [KREW W3 · 전체 파일](gb10-01/product-patches/w3/bench/file/response.txt) | [소스](gb10-01/product-patches/w3/bench/file/candidate.txt) | [17+3](gb10-01/product-patches/w3/bench/file/browser/assessment.json) | [성공](gb10-01/product-patches/w3/bench/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/w3/bench/file/browser/mobile-ticket.png) | 없음 |
| [KREW W3 · 변경분](gb10-01/product-patches/w3/bench/patch/response.txt) | [소스](gb10-01/product-patches/w3/bench/patch/candidate.txt) | [17+3](gb10-01/product-patches/w3/bench/patch/browser/assessment.json) | [성공](gb10-01/product-patches/w3/bench/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/w3/bench/patch/browser/mobile-ticket.png) | 없음 |
| [KREW Channel4 · 전체 파일](gb10-01/product-patches/channel4/bench/file/response.txt) | [소스](gb10-01/product-patches/channel4/bench/file/candidate.txt) | [17+3](gb10-01/product-patches/channel4/bench/file/browser/assessment.json) | [성공](gb10-01/product-patches/channel4/bench/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/channel4/bench/file/browser/mobile-ticket.png) | 없음 |
| [KREW Channel4 · 변경분](gb10-01/product-patches/channel4/bench/patch/response.txt) | [소스](gb10-01/product-patches/channel4/bench/patch/candidate.txt) | [17+3](gb10-01/product-patches/channel4/bench/patch/browser/assessment.json) | [성공](gb10-01/product-patches/channel4/bench/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/channel4/bench/patch/browser/mobile-ticket.png) | 없음 |
| [Sparkles H2 + DFlash2 · 전체 파일](gb10-01/product-patches/sparkles/bench/file/response.txt) | [소스](gb10-01/product-patches/sparkles/bench/file/candidate.txt) | [17+3](gb10-01/product-patches/sparkles/bench/file/browser/assessment.json) | [성공](gb10-01/product-patches/sparkles/bench/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/sparkles/bench/file/browser/mobile-ticket.png) | 없음 |
| [Sparkles H2 + DFlash2 · 변경분](gb10-01/product-patches/sparkles/bench/patch/response.txt) | [소스](gb10-01/product-patches/sparkles/bench/patch/candidate.txt) | [17+3](gb10-01/product-patches/sparkles/bench/patch/browser/assessment.json) | [성공](gb10-01/product-patches/sparkles/bench/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/sparkles/bench/patch/browser/mobile-ticket.png) | 없음 |
| [Hibana fast · 전체 파일](gb10-01/product-patches/hibana/bench/file/response.txt) | [소스](gb10-01/product-patches/hibana/bench/file/candidate.txt) | [17+3](gb10-01/product-patches/hibana/bench/file/browser/assessment.json) | [성공](gb10-01/product-patches/hibana/bench/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/hibana/bench/file/browser/mobile-ticket.png) | 없음 |
| [Hibana fast · 변경분](gb10-01/product-patches/hibana/bench/patch/response.txt) | [소스](gb10-01/product-patches/hibana/bench/patch/candidate.txt) | [17+3](gb10-01/product-patches/hibana/bench/patch/browser/assessment.json) | [성공](gb10-01/product-patches/hibana/bench/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/hibana/bench/patch/browser/mobile-ticket.png) | 없음 |

### 재고 발주

| 실행 · 응답 원문 | 적용 파일 | 기본 + 추가 | 데스크톱 | 모바일 | 남은 실패 |
|---|---:|---:|---:|---:|---:|
| [Transformers BF16 · 전체 파일](gb10-01/product-patches/native/stock/file/response.txt) | [소스](gb10-01/product-patches/native/stock/file/candidate.txt) | [17+3](gb10-01/product-patches/native/stock/file/browser/assessment.json) | [성공](gb10-01/product-patches/native/stock/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/native/stock/file/browser/mobile-ticket.png) | 없음 |
| [Transformers BF16 · 변경분](gb10-01/product-patches/native/stock/patch/response.txt) | [소스](gb10-01/product-patches/native/stock/patch/candidate.txt) | [17+3](gb10-01/product-patches/native/stock/patch/browser/assessment.json) | [성공](gb10-01/product-patches/native/stock/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/native/stock/patch/browser/mobile-ticket.png) | 없음 |
| [KREW BF16 · 전체 파일](gb10-01/product-patches/bf16/stock/file/response.txt) | [소스](gb10-01/product-patches/bf16/stock/file/candidate.txt) | [17+3](gb10-01/product-patches/bf16/stock/file/browser/assessment.json) | [성공](gb10-01/product-patches/bf16/stock/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/bf16/stock/file/browser/mobile-ticket.png) | 없음 |
| [KREW BF16 · 변경분](gb10-01/product-patches/bf16/stock/patch/response.txt) | [소스](gb10-01/product-patches/bf16/stock/patch/candidate.txt) | [17+3](gb10-01/product-patches/bf16/stock/patch/browser/assessment.json) | [성공](gb10-01/product-patches/bf16/stock/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/bf16/stock/patch/browser/mobile-ticket.png) | 없음 |
| [KREW W3 · 전체 파일](gb10-01/product-patches/w3/stock/file/response.txt) | [소스](gb10-01/product-patches/w3/stock/file/candidate.txt) | [17+3](gb10-01/product-patches/w3/stock/file/browser/assessment.json) | [성공](gb10-01/product-patches/w3/stock/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/w3/stock/file/browser/mobile-ticket.png) | 없음 |
| [KREW W3 · 변경분](gb10-01/product-patches/w3/stock/patch/response.txt) | [소스](gb10-01/product-patches/w3/stock/patch/candidate.txt) | [17+3](gb10-01/product-patches/w3/stock/patch/browser/assessment.json) | [성공](gb10-01/product-patches/w3/stock/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/w3/stock/patch/browser/mobile-ticket.png) | 없음 |
| [KREW Channel4 · 전체 파일](gb10-01/product-patches/channel4/stock/file/response.txt) | [소스](gb10-01/product-patches/channel4/stock/file/candidate.txt) | [17+3](gb10-01/product-patches/channel4/stock/file/browser/assessment.json) | [성공](gb10-01/product-patches/channel4/stock/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/channel4/stock/file/browser/mobile-ticket.png) | 없음 |
| [KREW Channel4 · 변경분](gb10-01/product-patches/channel4/stock/patch/response.txt) | [소스](gb10-01/product-patches/channel4/stock/patch/candidate.txt) | [17+3](gb10-01/product-patches/channel4/stock/patch/browser/assessment.json) | [성공](gb10-01/product-patches/channel4/stock/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/channel4/stock/patch/browser/mobile-ticket.png) | 없음 |
| [Sparkles H2 + DFlash2 · 전체 파일](gb10-01/product-patches/sparkles/stock/file/response.txt) | [소스](gb10-01/product-patches/sparkles/stock/file/candidate.txt) | [17+3](gb10-01/product-patches/sparkles/stock/file/browser/assessment.json) | [성공](gb10-01/product-patches/sparkles/stock/file/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/sparkles/stock/file/browser/mobile-ticket.png) | 없음 |
| [Sparkles H2 + DFlash2 · 변경분](gb10-01/product-patches/sparkles/stock/patch/response.txt) | [소스](gb10-01/product-patches/sparkles/stock/patch/candidate.txt) | [17+3](gb10-01/product-patches/sparkles/stock/patch/browser/assessment.json) | [성공](gb10-01/product-patches/sparkles/stock/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/sparkles/stock/patch/browser/mobile-ticket.png) | 없음 |
| [Hibana fast · 전체 파일](gb10-01/product-patches/hibana/stock/file/response.txt) | [소스](gb10-01/product-patches/hibana/stock/file/candidate.txt) | [14+2](gb10-01/product-patches/hibana/stock/file/browser/assessment.json) | [실패](gb10-01/product-patches/hibana/stock/file/browser/desktop-ticket.png) | [실패](gb10-01/product-patches/hibana/stock/file/browser/mobile-ticket.png) | pack, receive, again, day, desktop · wrong-number, mobile · wrong-number |
| [Hibana fast · 변경분](gb10-01/product-patches/hibana/stock/patch/response.txt) | [소스](gb10-01/product-patches/hibana/stock/patch/candidate.txt) | [17+3](gb10-01/product-patches/hibana/stock/patch/browser/assessment.json) | [성공](gb10-01/product-patches/hibana/stock/patch/browser/desktop-ticket.png) | [성공](gb10-01/product-patches/hibana/stock/patch/browser/mobile-ticket.png) | 없음 |

화면은 추가 시나리오에서 입력한 직후의 캡처다. 그 뒤 이뤄진 조작과 새로고침까지 통과해야 성공으로 판정했다. 아래 예시는 같은 제출에서 두 시나리오가 통과한 경우에만 해당 원본 캡처를 보여 준다.

### KREW W3 · 변경분의 실제 화면

비교 앱에는 원본과 KREW BF16의 실측 네 건을 입력했다. 이후 0.001초 허용, 토큰 소수 입력 거절, 필터·저장·기준 복원까지 확인했다. 재고는 가상 품목 다섯 개를 사용했다. 모임 컵의 입고 수량은 12개, 가격은 4,200원이고 두 품목을 입고한 뒤 남은 합계는 23,920원이다.

| 실험 비교 | 재고 발주 |
|---|---|
| ![실험 비교 실제 시나리오](gb10-01/product-patches/w3/bench/patch/browser/desktop-ticket.png) | ![재고 발주 실제 시나리오](gb10-01/product-patches/w3/stock/patch/browser/desktop-ticket.png) |
| [모바일 캡처](gb10-01/product-patches/w3/bench/patch/browser/mobile-ticket.png) · [검사 기록](gb10-01/product-patches/w3/bench/patch/browser/tickets.json) | [모바일 캡처](gb10-01/product-patches/w3/stock/patch/browser/mobile-ticket.png) · [검사 기록](gb10-01/product-patches/w3/stock/patch/browser/tickets.json) |

## 내려받은 파일을 브라우저 종료 후 다시 열면

앞서 각 단계의 검사를 모두 통과한 버전을 한 개씩 별도 파일로 열었다. 파일의 코드를 바꾸지 않았다. 각 파일에 대해 1,360px 창에서 입력하고 새로고침한 뒤 Chrome을 종료했다. 같은 컴퓨터·프로필·경로에서 Chrome을 새로 실행하고, 창을 390px로 설정한 상태에서 자료를 확인했다. 마지막으로 한 행을 지우고 다시 불러왔다.

이 표의 분모는 각 단계에서 통과해 재시작 검사에 들어간 파일 수다. 성공은 네 시점의 수치와 조작이 모두 맞았을 때만 인정했다. 같은 코드가 여러 경로에서 나온 경우도 각각 다시 실행했다. 앞에서 매긴 점수나 응답 시간은 바꾸지 않았다.

| 기존 합격판 | 기존 판정 기준 | 실험 비교 | 모임비 정산 | 재고 발주 | 전체 성공 / 검사 |
|---|---:|---:|---:|---:|---:|
| [첫 개발 최종판](gb10-01/product-reopen/product.json) | 17개 | 4/4 | 해당 없음 | 1/1 | 5/5 |
| [인수인계 수정판](gb10-01/product-reopen/handoff.json) | 20개 | 해당 없음 | 5/5 | 해당 없음 | 5/5 |
| [마지막 전체 파일](gb10-01/product-reopen/file.json) | 22개 | 6/6 | 해당 없음 | 5/5 | 11/11 |
| [마지막 변경분](gb10-01/product-reopen/patch.json) | 22개 | 6/6 | 해당 없음 | 6/6 | 12/12 |

앞 단계에서 합격해 이 검사로 넘어온 버전은 모두 재시작 후 편집까지 통과했다.

**직접 써 본 세 파일**은 서로 다른 단계에서 골랐다. 세 개를 하나의 경로가 납품한 실적으로 계산하지 않았다.

- [실험 비교 · KREW BF16](gb10-01/products/bf16/bench/r3/browser/product.html.txt) — 첫 실행과 역순 재실행을 포함한 10개 실측값에서 두 개의 213초대 시간이 소수 9자리까지 구분됐다. 선택한 기준도 유지됐다. 서로 다른 요청을 섞어 계산식을 검사한 자료다.
- [모임비 정산 · KREW BF16](gb10-01/product-updates/bf16/trip/browser/product.html.txt) — 결제자 3명과 분담 조합 7가지에 해당하는 지출 21건, 총 95,319원을 기록했다. 다시 열었을 때 지우 +10,291원, 민수 −28,057원, 수아 +17,766원으로 합이 0원이었다. 2원 지출 삭제 후 합계는 95,317원이었다.
- [재고 발주 · KREW Channel4](gb10-01/products/channel4/stock/r3/browser/product.html.txt) — 일곱 품목 중 두 종류를 입고했다. 사각 컵은 0개에서 50개, 리본은 3개에서 15개가 됐다. 두 품목에는 추가 발주가 없었고 나머지 합계는 34,115원이었다.

이는 고정한 Chrome 버전의 직접 열기 검사다. 다른 브라우저, 파일 위치 변경, 실제 모바일 기기나 장기간 보관에 대한 결과는 없다. [검사 코드](../../experiments/qwen4-products/reopen_chrome.py) · [입력·기대값 재구성](../../experiments/qwen4-products/reopen_check.py)

## 출력과 품질을 대조한 범위

같은 제출 방식을 사용할 때의 입력은 모든 실행에서 같았다. 내부 네 경로는 측정 뒤 다시 생성했다. 생성 ID와 전체 어휘 248,320개의 위치별 FP32 로짓 비트 해시, 최종 캐시 7종을 비교했다. 아래는 네 응답의 합이다.

| 프로필 | 대조 기준 | 생성 토큰 | 로짓 원소 | 상태 원소 |
|---|---:|---:|---:|---:|
| KREW BF16 | Transformers BF16 | 6,469 | 1,606,382,080 | 272,904,320 |
| KREW W3 | 같은 가중치로 한 토큰씩 | 6,357 | 1,578,570,240 | 271,720,320 |
| KREW Channel4 | 같은 가중치로 한 토큰씩 | 6,344 | 1,575,342,080 | 271,583,360 |

외부 엔진은 토큰과 응답, 브라우저 결과를 확인했다. 로짓과 캐시까지 검사하지 않았다. 성공 건수는 한 번씩 시도한 두 파일에 한정된다. 미적 선호, 보안, 실제 과금이나 장기간 운영 안정성은 평가하지 않았다. 저장소의 모델 코드는 실행되지 않는 텍스트로 제공한다.

[실행 순서와 방법](../../experiments/qwen4-products/README.md) · [입력과 패치 적용 코드](../../experiments/qwen4-products/patch_plan.py) · [실제 생성 경로](../../experiments/qwen4-products/run_patch.py)
