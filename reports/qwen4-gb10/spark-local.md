# 공개된 코드 작성 요청 45개로 GB10 배치 디코딩 비교하기

[외부 서버 측정 75건](spark-panel.md) · [데이터와 실행 조건을 고르는 화면](gb10-01/spark-panel/explore.html) · [같은 가중치로 다음 토큰 분포 검증](spark-fidelity.md) · [별도 32개 동시 요청 실험](gpuwerk.md)

## 45개 요청의 실행 결과

**BF16과 같은 결과가 필요할 때는 무손실 경로를 쓴다.** GB10 한 대에 8개 요청을 같이 넣으면 중앙값이 131.38토큰/초로 단일 요청의 3.51배였다. 첫 토큰이 나올 때까지의 시간도 0.248초에서 1.104초로 늘었다. 3.51배는 여러 요청의 처리량 차이다. 한 질문의 답이 빨리 나온다는 뜻은 아니다.

![동시에 1·2·4·8개 요청을 보낸 세 회차의 로컬 및 서버 처리량과 첫 토큰](gb10-01/spark-local/code.svg)

| 경로 | 동시 1개 | 2개 | 4개 | 8개 | 8개에서 3회 합산 | 8개에서 첫 토큰 | BF16과 전부 같은 답 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 무손실 BF16 | 37.43 | 58.67 | 87.60 | 131.38 | 130.64 | 1.104초 | **45/45** |
| 순환형 W3 | 59.41 | 103.53 | 161.90 | **242.66** | 241.75 | 0.716초 | 0/45 |
| Channel4 | 61.26 | 105.13 | 166.06 | 240.55 | **241.95** | **0.696초** | 0/45 |

속도 단위는 토큰/초다. 동시 8개에서 중앙값은 W3가 높고 세 회차의 6,144토큰을 총시간으로 나눈 값은 Channel4가 높았다. 두 경로의 관측 범위가 겹친다. 각각 세 번만 측정했고 가중치별로 서로 다른 시각에 실행했으므로 작은 차이로 우열을 정하지 않는다. 요청 수에 따라 입력의 고유 번호도 달라진다.

### 서버와의 차이

[외부 서버의 코드 작성 기록](spark-panel.md#공통-조건의-코드-요청-16건)에서 동시 8개의 중앙값은 Flux Engine 1.3.3이 472.37토큰/초, SparkQwen strict 0.9.3이 242.41토큰/초였다. 이때 첫 토큰 중앙값은 각각 0.347초와 0.494초였다. 로컬 W3는 공개 Flux 기록보다 처리량이 48.63% 낮다. 입력 길이는 같지만 측정 구간과 가중치 형식, 초안 사용이 다르다. [동시 32개로 서로 다른 공개 요청을 보낸 실험](gpuwerk.md#공개-요청-128개의-처리량과-첫-토큰)에서 얻은 364.94토큰/초도 이 비교에는 쓸 수 없다.

공개 데이터는 [처음 고정한 시점](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df)과 [네 커밋 뒤의 인덱스](https://github.com/Enntity/sparkmodelbench/blob/a569d6d688ce470ed3c6ad17887805106a00448b/site/data/leaderboard.json)를 다시 대조했다. `runs` 중 `model_family`가 `Qwen4-35B-A3B`인 75개 레코드의 순서와 필드가 모두 같았다. 두 배열을 [같은 JSON 형식](../../kernels/gb10-qwen4-lowbit/spark_receipts.py)으로 저장할 때의 SHA-256은 `ea272cf2a98de4ba5416165f692700d99c02135f0618fa315aac367e36877029`다.

### 출력과 정답을 구분하는 기준

- 모든 경로에서 45개 요청이 각각 256토큰까지 생성했다. 무손실 경로는 고정한 원본 Transformers 실행과 **11,520개 생성 ID, FP32 로짓 2,860,646,400개와 마지막 캐시 7종의 지문**이 일치했다. 원본은 한 요청씩 검증용으로만 실행했다. 원본과의 속도 비율은 여기에서 계산하지 않았다.
- W3와 Channel4는 각기 같은 가중치로 한 건씩 생성했을 때와 묶어서 실행했을 때 같은 검사를 통과했다. 두 양자화 방식 모두 원본과 256개 ID 전부가 같은 답변은 없었다. 0/45는 요청마다 하나 이상의 토큰이 달랐다는 뜻이다.
- 이 실험은 코드 정답을 채점하지 않는다. [별도의 450문항 평가](blend4.md)에서 정답은 BF16 306개, W3 310개, Channel4 313개였다. 원본이 맞혔다가 틀린 문항은 각각 W3 24개와 Channel4 20개였다. 이 수치로 Go 코드의 품질을 추정할 수 없다.

[전체 집계](gb10-01/spark-local/summary.json) · [원본 BF16](gb10-01/spark-local/reference.json) · [무손실](gb10-01/spark-local/lossless-plus.json) · [순환형 W3](gb10-01/spark-local/ring-mid.json) · [Channel4](gb10-01/spark-local/channel4.json)

## 어느 입력이 같은가

[코드 작성 문항](https://github.com/alexellis/rigmark/blob/946394fa53db83a6865f6e3ae56594e1c299fb2a/prompts.json)과 [요청마다 고유한 문자열을 붙이는 방법](https://github.com/alexellis/rigmark/blob/946394fa53db83a6865f6e3ae56594e1c299fb2a/bench.py#L618-L668)을 고정했다. 시스템 메시지와 Go 언어로 요청 속도 제한기를 작성하는 과제에 `sparkmodelbench-v1`과 라운드별 고유 번호를 적용한다. Qwen4 원본의 `tokenizer-compat`와 `reasoning_effort="low"`를 사용한다. 원본 프롬프트 파일은 공개한 SHA-256과 대조한다. 다른 프로젝트의 서버나 평가 프로그램을 실행하지 않는다.

동시 요청 1·2·4·8개를 각각 세 번 보낸다. 토큰화한 45개 요청의 길이는 149~157개이며, [비교 조건에 맞는 외부 서버 16개](spark-panel.md#공통-조건의-코드-요청-16건)의 **모든 라운드에서 입력 토큰 수와 순서가 일치**했다. 외부 서버가 처리한 원시 ID는 알 수 없다. 로컬 입력은 토큰 수와 ID 해시를 모두 보관한다.

## 무엇을 재는가

- **이번 측정은 로컬 모델 호출이다.** [공식 서버 측정](https://github.com/alexellis/rigmark/blob/946394fa53db83a6865f6e3ae56594e1c299fb2a/PROTOCOL.md#concurrency)은 HTTP 요청과 스트림 전송, 서버 스케줄링을 포함한다. 로컬 측정은 토큰화한 입력을 GPU에 둔 뒤 프리필부터 생성한 ID가 CPU에 도착하고 디코더가 반환할 때까지 잰다. 체크포인트 읽기, 그래프 준비, 토큰화, 네트워크와 문자열 변환은 제외한다. 외부 순위나 공식 RigMark 제출 자료로 사용하지 않는다.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) 전체 40층을 사용한다. 우선 원본 BF16을 복원하는 무손실 경로와 [Channel4](blend4.md), 순환형 W3의 **초안 없는** 결과를 측정한다. 각 경로의 248,320개 어휘 점수를 모두 계산하고 최댓값을 선택한다. 요청마다 독립된 상태를 갖고, 여러 입력의 가중치 읽기를 함께 처리한다. KV 저장 한도는 2,048토큰이다. 과거 요청에서 저장한 답은 쓰지 않는다.
- 한 요청당 최대 256토큰으로 자연 종료를 허용한다. 한 라운드의 실제 생성량을 전체 소요 시간으로 나누고 세 라운드의 **중앙값**을 보고한다. 첫 토큰 시간은 한 묶음의 요청이 모두 준비된 시각부터 센다. 출력이 길이 제한에 걸릴 수 있으므로 이 자료로 코드의 완성도나 테스트 통과 여부를 판단하지 않는다.

## 어떻게 출력 차이를 검출하는가

[W3 상향 투영의 워프 수를 바꾼 시험](w3-routes.md#전체-모델의-처리량과-일치-여부)에서도 같은 8개 동시 요청 세 묶음을 사용했다. 처리량은 0.83% 높았다.

가중치마다 프롬프트를 하나씩 넣어 생성 ID, FP32로 보관한 전체 어휘 로짓과 마지막 캐시 7종의 SHA-256을 계산한다. 별도의 검증 실행에서 배치 크기만 바꿔 대조한다. 캐시는 슬롯이 해제되기 전에 읽고 각 시점의 로짓이 유한한지, 최댓값의 ID가 반환된 토큰과 같은지 확인한다. 무손실 BF16 경로는 원본 Transformers의 결과까지 일치해야 한다. 두 양자화 방식은 각자 같은 가중치의 직렬 실행을 기준으로 쓰며 원본과 동일한 응답 수도 별도로 센다.

시간을 재는 실행은 원본을 다시 계산하지 않는다. 모든 ID를 받은 뒤 기록한 해시와 대조한다. 커널 검증을 위해 보관한 정보는 시간, 개수와 지문으로 제한했다.

[코드 입력 검사](../../kernels/gb10-qwen4-lowbit/spark_local_run.py)에서는 먼저 마지막 여덟 개 요청의 직렬 W3 결과를 구했다. 그중 앞의 2개, 4개, 8개로 각각 8토큰까지 생성했다. 세 경우 모두 생성 ID와 전체 FP32 로짓, 종료 캐시가 직렬 결과와 일치했다. 시간을 재는 호출에서도 토큰과 슬롯 배치를 확인했다. 이 짧은 시험은 전체 길이의 처리량에 포함하지 않는다.

## 기록 검산과 재실행

저장소 루트에서 Python 표준 라이브러리로 실행한다. `--git`은 원본 소스 이력까지 확보했을 때 쓴다. 그림은 [검산 프로그램](../../kernels/gb10-qwen4-lowbit/spark_local_view.py)이 동일한 집계에서 다시 만든다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES spark_local_check.py --git
python3 -BES spark_local_view.py
```

새로 측정하려면 [패키지 빌드와 가중치 준비](../../kernels/gb10-qwen4-lowbit/README.md) 후 같은 디렉터리에서 실행한다. `CKPT`는 고정한 Qwen4 체크포인트, `PRIVATE`은 검증 대상과 동일한 `ring-mid.safetensors`와 `channel4.safetensors`가 있는 비공개 폴더다. `RIG`는 [RigMark](https://github.com/alexellis/rigmark/tree/946394fa53db83a6865f6e3ae56594e1c299fb2a)의 해당 커밋을 담은 bare Git 저장소다. 프로그램은 Git 객체에서 프롬프트를 읽는다. `RESULT`는 비어 있는 새 결과 폴더를 지정한다. 이전 버전에서 파일을 GPU로 직접 읽는 경로는 [오류가 재현](mapped-pack.md)됐다. **CPU에서 먼저 복사하도록 수정된 빌드**를 사용한다.

```bash
export HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.775
for mode in ring-mid channel4 reference lossless-plus
do
  python -Bu spark_local_run.py "$CKPT" "$PRIVATE" "$RIG" "$RESULT" "$mode" || break
done
python -BES spark_local_check.py "$RESULT" --git --write
python -BES spark_local_view.py "$RESULT" --write
```
