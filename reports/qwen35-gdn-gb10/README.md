# DGX Spark에서 Qwen3.5 GDN 실행 경로 비교

2026년 11월 30일 · NVIDIA GB10 한 대 · AutoTrust Decider Mini 9B

기본 Atlas 경로와 SM121 매핑만 제외한 Hub FLA 경로를 비교했습니다. 같은 모델과 입력에서 Hub 경로의 프리필 시간이 12.0~16.5% 짧았습니다. 전체 모델의 입력 처리 시간을 쟀고 합성곱과 정규화 구현도 달라질 수 있습니다. GDN 연산 하나의 성능이나 최신 커널의 우열은 이 기록으로 판단하기 어렵습니다.

| 입력 토큰 | Atlas ms | Hub FLA ms | 시간 단축률 | 첫 번째 쌍 | 두 번째 쌍 |
|---:|---:|---:|---:|---:|---:|
| 512 | 219.57 | 193.20 | 12.0% | 10.4% | 13.6% |
| 2,048 | 775.44 | 663.31 | 14.5% | 15.6% | 13.3% |
| 8,192 | 3,015.31 | 2,518.12 | 16.5% | 16.8% | 16.2% |

[개별 시간 60개](timings.csv) · [요약 3행](prefill.csv) · [출력 비교 6건](logit_checks.csv) · [실행 방법과 환경](../../kernels/qwen35-gdn-gb10/README.md)

## 결과를 다시 계산하는 방법

각 입력 길이에서 실행별 측정값 5개의 중앙값을 구한 뒤 경로별 중앙값 두 개를 평균합니다. 단축률은 100 × (1 − Hub 평균 / Atlas 평균)입니다. 두 쌍은 실행 순서 1·2와 3·4를 뜻합니다. 소수점 반올림은 마지막에 합니다.

마지막 토큰의 1위 후보는 6건 모두 같았고 최대 KL 발산은 약 6.23×10⁻⁵였습니다. 무작위 토큰을 사용해 언어 모델 출력을 확인한 결과입니다. 실제 판정 헤드의 선택지별 확률은 후속 실험에서 확인할 예정입니다.

## 버전과 후속 검증

- [성능 제안 #51544](https://github.com/huggingface/transformers/issues/51544)에 원래 비교 조건과 최소 실행 코드를 공개했습니다. 이 기록의 지연 시간은 캐시를 끄고 측정했습니다.
- [캐시 오류 #51543](https://github.com/huggingface/transformers/issues/51543)은 [PR #51665](https://github.com/huggingface/transformers/pull/51665)에서 수정됐습니다. 수정된 Atlas와 Hub FLA v3 비교, 두 번째 장비 검증은 남아 있습니다.
- 개별 시간은 실험 당시 기록의 times_ms 값을 그대로 옮겼습니다. 장비는 spark-01로 표기했으며 로컬 경로와 장비 이름은 제외했습니다. 출력 비교 파일은 당시 저장한 로짓 비교 통계입니다.

## English summary

On one GB10, bypassing the SM121 Atlas layer mapping reduced BF16 prefill latency by 12.0–16.5% across three input lengths. Both adjacent pairs favored the Hub FLA path. This comparison covers the full forward pass on the November builds. It does not establish the cause of the difference, performance on the fixed Atlas build, or agreement on real decisions.
