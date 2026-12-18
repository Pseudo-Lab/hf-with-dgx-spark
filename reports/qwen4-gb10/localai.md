# LocalAI가 공개한 Qwen 4 GB10 추론을 같은 기준으로 읽기

[제작자 보고서](https://github.com/mudler/qwen4-benchmarks/blob/2b794629878c8476d68a8ef2bb03f6839771f587/reports/release.md) · [24개 실행이 포함된 공개 기록](https://github.com/mudler/qwen4-benchmarks/blob/2b794629878c8476d68a8ef2bb03f6839771f587/data/release/measurements.json) · [GB10 수치와 해시](gb10-01/localai/bursts.json) · [여섯 조건 집계](gb10-01/localai/summary.json) · [검사 코드](../../kernels/gb10-qwen4-lowbit/localai_check.py)

**한 요청에서는 512토큰을 읽고 128토큰을 만들 때 초당 70.84토큰, 8개 요청에서는 합쳐서 147.63토큰**이 공개 개발판의 기록이다. 여러 버전의 속도와 출력 해시를 같이 살펴봤다. 아래 수치는 외부 작성자가 2026년 12월 15일에 실행한 결과를 재집계한 것이다.

## 동일한 가중치에서 두 서버 비교

[LocalAI v5.2.0](https://github.com/mudler/LocalAI/commit/238b1cbdb5d3c60cb33e62f3afef347c520a6921) → [개발판](https://github.com/mudler/LocalAI/commit/16714e5e468e4a9b4dcd6c42c61d0067e1afc57b) 순서다. API 서버와 llama.cpp 버전([a4e5552d](https://github.com/ggml-org/llama.cpp/commit/a4e5552dbbb8128d5a3335b7dafba40a45a24eac) → [467be7e2](https://github.com/ggml-org/llama.cpp/commit/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb)), 자동 MTP 동작이 함께 달라진다. 초안 길이 상한은 6이다. 특정 CUDA 커널 하나의 효과로 해석하지 않는다.

| 동시 요청 | 입력 | 캐시 사용 | 합산 토큰/초 | 요청당 디코딩 토큰/초 | 첫 텍스트 ms | 텍스트 일치 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0 | 66.38 → 70.84 | 81.73 → 88.36 | 391.39 → 369.39 | 0/6 |
| 4 | 512 | 0 | 103.36 → 122.90 | 33.96 → 42.40 | 1198.38 → 1152.80 | 3/24 |
| 8 | 512 | 0 | 129.26 → 147.63 | 23.45 → 30.36 | 2488.31 → 2375.00 | 4/48 |
| 1 | 4,096 | 0 | 36.49 → 36.55 | 84.83 → 78.93 | 2009.14 → 1885.60 | 0/6 |
| 1 | 16,384 | 0 | 12.73 → 14.23 | 65.92 → 79.72 | 8159.70 → 7442.18 | 0/6 |
| 1 | 16,384 | 2,048 | 14.48 → 16.17 | 71.02 → 83.89 | 7058.95 → 6393.83 | 0/6 |

[측정 프로그램](https://github.com/mudler/qwen4-benchmarks/blob/2b794629878c8476d68a8ef2bb03f6839771f587/harness/release/trial.py)은 템플릿 없는 문자열을 `/v1/completions`에 보내 스트리밍했다. 온도 0, 시드 1, 문맥 상한 32,768, 최대 생성 길이 128, EOS 허용, 프롬프트 캐시 비활성 요청이다. [집계 프로그램](https://github.com/mudler/qwen4-benchmarks/blob/2b794629878c8476d68a8ef2bb03f6839771f587/harness/release/collect.py)의 실제 길이 확인을 거친 행만 남겼다.

- 24개 실행 기록에서 4회씩 총 96개 묶음이다. 각 실행의 첫 묶음을 제외하고 두 순서에서 각각 3회, 총 6회의 중앙값을 계산했다. 요청별로 측정한 지표는 한 묶음 안에서도 중앙값을 먼저 냈다.
- 합산 처리량은 전체 생성 토큰 수를 첫 요청 전송부터 마지막 응답 수신까지 걸린 시간으로 나눈 값이다. 디코딩은 비어 있지 않은 첫 텍스트와 마지막 텍스트 사이의 초로 127을 나눈다. 한 번의 전송에 여러 토큰이 올 수 있어 토큰별 GPU 계산 시간과는 차이가 있다.
- 16,384토큰의 마지막 행은 4,096토큰 입력 뒤에 일부 상태를 재사용해 14,336토큰만 새로 계산했다. 이 행을 독립 프로세스에서 16,384토큰 전체를 계산한 행과 분리했다. 개발판에서 두 값을 섞으면 초당 14.23토큰과 16.17토큰을 혼동하게 된다.

캐시를 쓰지 않은 다섯 조건에서 **같은 입력의 텍스트가 일치한 것은 90쌍 중 7쌍**이다. 요청 순서, 반복과 입력 번호를 맞춰 최종 텍스트의 SHA-256을 대조했다. 공개된 해시는 로짓, 토큰 ID나 정답 여부를 제공하지 않는다. 답변의 질과 달라진 원인은 이 자료만으로 판단할 수 없다. KREW에서는 같은 가중치의 단독 실행과 [전체 로짓 및 캐시가 일치하는지](queue128.md), 정밀도를 바꾸면 [정답이 어떻게 달라지는지](h16-answers.md) 각각 검사한다.

## 가중치와 입력 재현

[고정된 APEX I-Balanced 모델 카드](https://huggingface.co/mudler/Qwen4-35B-A3B-APEX-GGUF/blob/17f573d037559d453433d03d220db4be3222565b/README.md)는 중간 전문가에 Q5_K를 쓰며 해당되는 곳에 캘리브레이션 통계를 썼다고 밝힌다. MTP 블록은 해당 통계의 범위 밖이다. Hub에서 [파일](https://huggingface.co/mudler/Qwen4-35B-A3B-APEX-GGUF/blob/17f573d037559d453433d03d220db4be3222565b/Qwen4-35B-A3B-APEX-I-Balanced.gguf)의 메타데이터를 확인했다. 38,006,269,984바이트이고 LFS SHA-256은 `09e87cd53e9ea2416340bc17404f8b772cea8cc57706cb047ab9672cde30f0d0`로 측정 파일과 같다. 무보정 4비트 이하 모델을 비교할 때는 별도 분류가 필요하다.

[입력 생성기](https://github.com/mudler/qwen4-benchmarks/blob/2b794629878c8476d68a8ef2bb03f6839771f587/harness/extended/workload.py)는 CPython 3.12.3 도움말에서 가져온 본문을 자르고 질의를 붙인다. KREW 환경에서 토크나이저 JSON 해시 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`와 `tokenizers==0.23.3`으로 다시 생성했다. [해시 목록](https://github.com/mudler/qwen4-benchmarks/blob/2b794629878c8476d68a8ef2bb03f6839771f587/harness/extended/workload.sha256) 20개와 모두 일치했다. 루프백 HTTP와 연결해 비교할 때도 32개 동시 접속이나 입력 길이가 다른 서버의 수치를 이 표에 섞지 않는다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES localai_check.py
python3 -BES test_localai_check.py
# 공개 저장소를 아래 커밋으로 별도 체크아웃한 경우 원자료에서 다시 추출
# 2b794629878c8476d68a8ef2bb03f6839771f587
python3 -BES localai_check.py --checkout "$LOCALAI_BENCHMARKS"
```
