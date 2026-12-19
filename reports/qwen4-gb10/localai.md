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

## 같은 입력을 GB10에서 직접 처리한 결과

[호출 기록과 검산 결과](gb10-01/raw-http/) · [요청 코드](../../kernels/gb10-qwen4-lowbit/raw_http_run.py) · [요청별 시간과 해시 검증](../../kernels/gb10-qwen4-lowbit/raw_http_check.py) · [그림·표 재생성](../../kernels/gb10-qwen4-lowbit/raw_http_view.py)

**공개 개발판과 같은 입력을 보냈을 때 W3의 입력 포함 처리량은 다섯 조건 모두 높았다.** 차이는 4개 요청에서 +12.50%, 512토큰 단일 입력에서 +56.77%였다. 여기서 LocalAI는 공개된 다른 GB10의 기록이다. 서버, 가중치와 생성 문장이 다르다. 커널 하나의 개선 폭이나 답변 품질의 우열로 해석할 수 없다.

![5개 요청 조건에서 공개 개발판과 KREW의 합산 처리량, 요청당 속도와 첫 텍스트 시간](gb10-01/raw-http/clients.svg)

두 처리량의 단위는 토큰/초다. 합계 변화는 같은 조건의 공개 개발판 대비다.

<!-- start raw HTTP table -->
| 동시 요청 | 입력 토큰 | 경로 | 입력 포함 합계 | 요청당 디코딩 | 첫 텍스트 ms | 합계 변화 |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 512 | LocalAI 개발판 | 70.84 | 88.36 | 369.39 | 기준 |
| 1 | 512 | KREW BF16 무손실 | 67.54 | 82.02 | 342.27 | -4.67% |
| 1 | 512 | KREW W3 | 111.06 | 134.61 | 208.61 | +56.77% |
| 4 | 512 | LocalAI 개발판 | 122.90 | 42.40 | 1152.80 | 기준 |
| 4 | 512 | KREW BF16 무손실 | 82.06 | 24.02 | 969.07 | -33.23% |
| 4 | 512 | KREW W3 | 138.26 | 42.41 | 708.52 | +12.50% |
| 8 | 512 | LocalAI 개발판 | 147.63 | 30.36 | 2375.00 | 기준 |
| 8 | 512 | KREW BF16 무손실 | 111.74 | 16.54 | 1438.52 | -24.31% |
| 8 | 512 | KREW W3 | 191.05 | 29.84 | 1064.70 | +29.41% |
| 1 | 4,096 | LocalAI 개발판 | 36.55 | 78.93 | 1885.60 | 기준 |
| 1 | 4,096 | KREW BF16 무손실 | 37.42 | 63.58 | 1421.82 | +2.38% |
| 1 | 4,096 | KREW W3 | 57.29 | 140.59 | 1332.31 | +56.76% |
| 1 | 16,384 | LocalAI 개발판 | 14.23 | 79.72 | 7442.18 | 기준 |
| 1 | 16,384 | KREW BF16 무손실 | 17.44 | 68.11 | 5468.87 | +22.59% |
| 1 | 16,384 | KREW W3 | 20.64 | 121.12 | 5155.30 | +45.05% |

서로 다른 입력 44개에서 BF16과 W3의 전체 생성 토큰열이 일치한 경우는 0개다. 모든 FP32 로짓이 일치한 경우는 0개, 마지막 캐시 일곱 종류가 전부 일치한 경우는 0개였다.
<!-- end raw HTTP table -->

### 이 수치를 사용할 때

**원본 BF16과 같은 출력이 필요할 때** 16,384토큰 입력에서 KREW의 첫 텍스트가 1.97초 먼저 도착했다. 이후 디코딩은 더 느렸지만 입력을 포함하면 14.23에서 17.44토큰/초로 22.59% 높았다. 4,096토큰에서는 2.38% 높았다. 512토큰 입력에서는 동시 요청 1·4·8개 순서로 각각 4.67%, 33.23%, 24.31% 낮았다.

- 512토큰짜리 8건을 한 번에 보내면 W3 합계는 191.05토큰/초다. 요청당 디코딩은 29.84토큰/초로 공개 개발판의 30.36에 조금 못 미친다. 첫 텍스트까지는 1,064.70ms로 2,375.00ms보다 짧다. 같은 8건에서 BF16 무손실은 111.74토큰/초다. 원본과의 일치가 필수라면 BF16 무손실 행을 기준으로 삼는다.
- W3 8건의 합계는 여섯 번에 걸쳐 187.47~191.80토큰/초였고, BF16 무손실은 107.72~134.56이었다. 4,096토큰 W3 단일 요청은 50.05~69.06이었다. 정해진 질의가 달라지면 같은 MTP 초안 길이를 써도 수용하는 토큰 수가 다르다. 측정 중 장치는 순차 사용했고 별도 빌드와 기록 검산이 CPU를 사용했다. 이 범위는 준비 실행을 제외한 여섯 관측치의 최솟값과 최댓값이다.
- W3는 공개 개발판과 비교한 90쌍 중 텍스트가 같은 경우가 없었다. BF16 무손실도 5쌍에서만 일치했다. 공개 자료에는 출력 해시만 있고 정답은 없다. 입력 캐시를 재사용하지 않고 128토큰씩 생성한 측정과 [채점 가능한 450문항](answer-changes.md)의 결과를 구분한다.

### 검산한 내용

같은 빌드에서 단위 검사 13개와 GPU 회귀 시험 412개가 통과했다.

1. [입력 검사](../../kernels/gb10-qwen4-lowbit/localai_inputs.py)는 파일 20개, 요청 60개, 중복을 뺀 입력 44개를 확인했다. 원문과 토큰 ID, HTTP 본문의 해시를 보관했다. 채팅 템플릿을 붙이거나 프롬프트 캐시를 재사용하지 않았다. LocalAI의 2,048토큰을 재사용한 행은 제외했다.
2. Qwen 4 40개 층 전체에서 BF16 무손실(`lossless-plus`)은 원본 Transformers와, 무보정 W3(`ring-mid`)는 같은 가중치의 단독 탐욕 생성과 비교했다. 기준 계산은 별도 실행이다. 각 쌍에서 60건의 **7,680개 ID와 1,907,097,600개 FP32 로짓**, 마지막 캐시 일곱 종류가 일치했다. 어휘는 248,320개다. EOS를 허용했고 모두 상한 128개에 도달했다. 이 비교로 새 프롬프트나 다른 런타임에서의 동등성을 보증할 수는 없다.
3. 단일 요청에서는 문맥 상한 32,768에 MTP 7단계와 접미사 후보 검증을 사용했다. 4·8개 요청은 상한 2,048에 네 개씩 입력을 처리한 뒤 초안 없이 일괄 디코딩했다. KREW의 실행 순서는 각 입력 묶음에서 W3, BF16 원본, BF16 무손실로 고정했다. 단일 요청의 BF16과 W3에 같은 후보 생성 설정을 썼다. 공개 서버의 MTP 상한은 6이다. 설치 환경에 없는 합성곱과 순환 연산 일부는 Transformers의 PyTorch 대체 경로가 사용됐다.
4. [측정 전용 서버](../../kernels/gb10-qwen4-lowbit/localai_loopback.py)가 IPv4 루프백의 `/v1/completions`로 고정된 입력만 받는다. 준비된 클라이언트들이 동시에 요청을 시작한다. 서버가 본문을 읽어 토큰화하고, 확정된 토큰을 텍스트로 바꿔 SSE로 전송한다. 첫 텍스트 시간은 전송 시작부터 클라이언트가 빈 문자열이 아닌 첫 조각을 읽을 때까지다. 로짓 기록은 끄고 전송된 ID와 디코딩한 문자열, 길이, 종료 사유와 사용량을 검사했다.
5. 각 경로에서 다섯 조건을 두 차례 실행했다. 동시 요청 4·8건과 긴 입력 두 길이는 두 번째 차례에 순서를 뒤집었다. 조건별 네 묶음 중 첫 번째를 두 번 모두 제외해 경로당 30개 묶음, 90건, 11,520토큰을 집계했다. 합계는 각 묶음의 첫 요청 시작부터 마지막 응답 완료까지다. 요청별 지표는 한 묶음 안에서 중앙값을 낸 다음 여섯 묶음의 중앙값을 썼다. 프로세스 시작, 모델 적재, 그래프 캡처와 기준 계산은 제외했다.

### 로컬 HTTP 비교 재현

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES raw_http_check.py --git
python3 -BES raw_http_view.py --git
python3 -BES test_localai_loopback.py
python3 -BES test_raw_http_check.py
```

재측정에는 위 [공개 저장소](https://github.com/mudler/qwen4-benchmarks/tree/2b794629878c8476d68a8ef2bb03f6839771f587)와 KREW의 [측정 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/340b3f88d7236122e542c271ae5f8bb8b7b6ef8d)을 사용한다. `CKPT`에는 고정한 원본과 `tokenizer-compat`, `PRIVATE`에는 저장된 W3 체크포인트, `PROMPTS`와 `OUTPUT`에는 새로 만든 디렉터리를 지정한다. GB10에서 같은 커밋으로 네 커널을 빌드한 뒤 실행한다. 큰 모델 세 개를 차례로 올리는 실험이므로 프로세스마다 메모리 여유를 확인한다.

```bash
python "$LOCALAI_BENCHMARKS/harness/extended/workload.py" \
    "$CKPT/tokenizer-compat/tokenizer.json" "$PROMPTS"
for band in one many long
do
    for profile in ring-mid reference lossless-plus
    do
        python -Bu raw_http_run.py "$CKPT" "$PRIVATE" "$PROMPTS" "$OUTPUT" \
            "$profile" --band "$band"
    done
done
python -BES raw_http_check.py "$OUTPUT" --git --write
```
