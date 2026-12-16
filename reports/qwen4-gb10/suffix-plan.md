# 한 답변에 반복해서 나오는 토큰을 초안으로 쓰면

[제안 규칙](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/suffix.py) · [MTP 호출](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/draft.py) · [검증 및 상태 반영](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/stream.py) · [측정](../../kernels/gb10-qwen4-lowbit/dash_run.py) · [검사](../../kernels/gb10-qwen4-lowbit/dash_check.py)

## 목표와 비교할 입력

GB10 한 대에서 같은 40층과 가중치를 유지하고, 이미 생성한 문자열을 이용해 초안 모델의 호출을 줄인다. 주 비교는 **코드 문항에서 기존 MTP와 반복 구간 재사용의 디코딩 속도 중앙값**이다. 문항마다 세 번씩의 속도를 기록하고 산문과 한국어 두 문항도 따로 살핀다. 이 실험의 코드 입력은 반복을 유도하는 것을 알고 선택했다. 일반 코딩 성능을 대표하지 않는다.

- [sojufx가 사용한 시험](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe/blob/b2820463198448c04548c8d4e5b35d40db12854c/README.md#L21-L34)을 따라 [sparkDash 1.8.6의 코드와 산문](https://github.com/MiaAI-Lab/sparkDash/blob/cc44d3527e7ddd339f513bb205dce4f37072beff/src/shared/llmPrompts.js#L53-L68)을 사용한다. 코드는 이름만 바꾼 파이썬 함수를 여러 개 만들도록 요청한다. 산문은 해시맵에 관한 설명이다. [파일 해시와 상수 부분](../../kernels/gb10-qwen4-lowbit/dash_inputs.py)만 읽고 JavaScript는 실행하지 않는다.
- [입력 선택과 요청 방식](https://github.com/MiaAI-Lab/sparkDash/blob/cc44d3527e7ddd339f513bb205dce4f37072beff/server/collectors/DecodeBench.js#L100-L128)에 맞춰 동시 요청 1개, 생각 모드 끔, 그리디, 출력 최대 400토큰으로 설정한다. 같은 입력으로 32토큰까지 예열한다. 별도로 만든 한국어 표와 설명은 각각 최대 256토큰이다. EOS가 나오면 멈춘다.
- [측정식](https://github.com/MiaAI-Lab/sparkDash/blob/cc44d3527e7ddd339f513bb205dce4f37072beff/server/collectors/LlmStreaming.js#L608-L622)에 따라 디코딩 처리량은 출력 길이에서 하나를 뺀 값을 첫 토큰과 마지막 토큰의 도착 시각 차로 나눈다. 우리 실행은 로컬 프로세스가 CPU에서 ID를 받은 시각을 쓴다. 서버의 텍스트 스트림, 접두부 캐시, 추론 엔진, 양자화 정밀도가 외부 발표와 다르다. HTTP 지연은 포함하지 않고 새 요청의 프리필은 매번 수행한다.

## 재사용 조건

1. 요청마다 빈 색인으로 시작한다. 현재 답변에서 목표 모델이 확정한 출력 ID만 CPU에 기록한다. 입력 프롬프트, 이전 요청이나 평가용 정답은 검색하지 않는다.
2. 마지막 8개와 같은 패턴을 이전 구간에서 찾는다. 한 토큰 또는 붙어 있는 두 토큰은 달라도 된다. 처음과 끝 3개씩을 열쇠로 쓰고 각 열쇠에서 가장 최근의 후보 8개만 남긴다. 뒤에 이미 확정된 토큰이 7개 있는 구간만 등록한다.
3. 일치하는 최신 두 후보의 뒤쪽에서 4개 이상이 같을 때 길이 4~7의 제안을 만든다. 출력 한도를 넘는 후보는 쓰지 않는다. 현재 위치에서 첫 MTP 토큰이 시작 ID와 같고 기존 상위 128개 후보에 대한 정규화 점수가 0.75 이상일 때만 첫 토큰 뒤의 나머지 3~6개를 가져온다. 첫 MTP 호출은 직전 검증 블록의 상태를 초안 모델에 반영하는 역할도 한다.
4. 원래 방식대로 각 위치에서 목표 모델이 선택한 토큰으로 검증한다. 틀린 제안은 그 자리에서 목표 모델의 선택으로 교정하고 뒤의 상태를 되돌린다. [무손실 출력층](../../kernels/gb10-qwen4-lowbit/SCREENING.md)은 상한으로 탈락시킨 후보를 제외하고 BF16으로 1위를 정한다. ID만 요청한 경우에도 기준 모델을 다시 실행하지 않는다.

## 실험 순서

- 원본 Transformers는 별도 프로세스에서 세 차례 잰다. KREW는 `--rust-mtp7 --rust-attn-proj`를 고정하고, 같은 프로세스에서 재사용을 끈 A와 켠 B를 A B B A A B 순으로 측정한다. 각 회차의 입력 순서는 코드, 산문, 한국어 표, 한국어 설명으로 고정한다. 모델 로드, 그래프 준비와 토큰화는 제외한다.
- 별도 검증에서 세 방식 모두 입력별로 생성한 전체 어휘 FP32 로짓의 원시 바이트, 생성 ID와 최종 캐시를 대조한다. ID 전용 시간 측정에서는 모든 출력이 동일해야 하고 KREW의 최종 캐시도 측정 구간 밖에서 대조한다. 설정별 세 회의 제안 수, 검증 폭, 채택 수 및 복사 수가 달라지면 집계를 중단한다.
- 한 장치에서 같은 질문을 반복한다. 상황에 따라 제안 비용이 늘거나 잘못된 후보를 일찍 거절할 수 있다. 범용 기본값 채택 여부는 별도 문항군을 보고 결정한다.

## 재현

[네 패키지 빌드](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)와 [고정 모델 준비](../../kernels/gb10-qwen4-lowbit/STREAM.md)를 마친 뒤 `kernels/gb10-qwen4-lowbit`에서 실행한다. `RAW`에는 검증한 `reference.json`이 필요하다. `RUN`은 새 결과 경로다. 외부 입력 파일은 커밋하지 않는다.

```bash
mkdir -p "$RUN"
curl -fLsS https://raw.githubusercontent.com/MiaAI-Lab/sparkDash/cc44d3527e7ddd339f513bb205dce4f37072beff/src/shared/llmPrompts.js \
  -o "$RUN/llmPrompts.js"
for mode in reference suffix; do
  python dash_run.py "$mode" "$CKPT" "$RAW" "$RUN/llmPrompts.js" "$RUN"
done
python -BES dash_check.py "$RUN" --records "$RAW" --git --write
```

[생성 명령](../../kernels/gb10-qwen4-lowbit/README.md)에서 `--rust-mtp7 --rust-attn-proj --reuse-suffix`로 켠다. `--jsonl`에 기록한 `copied_proposals`는 첫 MTP 토큰 다음에 가져온 개수, `copied_matches`는 그중 실제로 채택한 개수, `mtp_steps`는 MTP가 직접 계산한 토큰 수다.
