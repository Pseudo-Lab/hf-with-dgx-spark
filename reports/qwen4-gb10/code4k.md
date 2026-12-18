# BigCodeBench로 비교한 Qwen 4 단일 요청

[Magnitude의 공개 표](https://magnitude.dev/benchmarks)는 128GB DGX Spark와 내부 SSD에서 Qwen 4 35B A3B의 **디코딩 162토큰/초**를 보고한다. 가중치는 RadixArk ModelOpt NVFP4, 디스크 크기는 44GB, 초안 모델은 DFlash 2다. 4k 코드 대화 한 개를 처리하고 프롬프트 캐시를 끈 조건이다. 공개 표에는 측정한 문제 번호, 프롬프트의 토큰 ID, 생성한 길이와 개별 시간이 없어 그 수치의 재현 여부를 판정할 수 없다.

## 측정할 입력을 고정한 방법

[0.3.20의 대화 구성 코드](https://github.com/magnitudedev/magnitude/blob/85dcc5a8670583b4e03d831deba66f7184b13335/inference/evaluation/fixtures/src/magnitude_fixtures/bigcodebench.py)와 [길이 선택 규칙](https://github.com/magnitudedev/magnitude/blob/85dcc5a8670583b4e03d831deba66f7184b13335/inference/evaluation/fixtures/src/magnitude_fixtures/session.py)을 참고했다. [BigCodeBench v0.1.4](https://huggingface.co/datasets/bigcode/bigcodebench/tree/b74c0d0bf70d2c0bc459be537895cca163007f1a/data)의 끝에서 네 문제를 택했다. 한 번에 한 문제씩 독립적으로 실행하기 위한 네 입력이다.

| 마지막 문제 | 앞선 문답 수 | 실제 입력 | 마지막 정답 포함 | 문답 하나 더 포함 |
| --- | ---: | ---: | ---: | ---: |
| 1139 | 13 | 3,804 | 3,953 | 4,170 |
| 1138 | 13 | 3,811 | 3,867 | 4,253 |
| 1137 | 13 | 3,845 | 4,059 | 4,390 |
| 1136 | 13 | 3,893 | 4,078 | 4,322 |

길이의 단위는 [원본 Qwen 4](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 토큰이다. `enable_thinking=False`로 시스템 메시지와 마지막 정답까지 넣은 대화가 4,096토큰을 넘지 않는 한도에서 직전 문답을 최근 것부터 추가한다. 실제 추론 때는 **마지막 정답을 빼고** 답변 시작 표시를 붙인다. 네 입력은 총 15,353토큰이고 생성 상한은 각각 1,024토큰이다. 문제마다 앞선 예시들이 서로 겹치므로 독립적인 코드 정답률 표본으로 해석할 수 없다. 생성한 코드는 실행하지 않는다.

## 재검사

[입력별 해시와 환경](gb10-01/code4k/inputs.json)에는 문제나 정답 본문을 넣지 않았다. [검사 코드](../../kernels/gb10-qwen4-lowbit/code4k.py)는 원본 파일의 SHA-256, 대화 메시지와 토큰 ID의 해시, 전후 길이를 대조한다. [경계 검사](../../kernels/gb10-qwen4-lowbit/test_code4k.py)는 길이가 딱 맞는 경우, 잘못된 번호, 변조, 실제 요청에 마지막 정답이 들어가는 회귀를 확인한다.

저장소 루트에서 앞의 두 명령은 CPU와 표준 라이브러리만 필요하다. 입력을 다시 만들려면 `CKPT`를 `tokenizer-compat`가 있는 원본 스냅샷으로, `DATA`를 다운로드 폴더로 지정한다. 재생성에는 Transformers와 PyArrow 22.0.0을 사용했다.

```sh
cd kernels/gb10-qwen4-lowbit
python -BES code4k.py
python -BES test_code4k.py
hf download bigcode/bigcodebench data/v0.1.4-00000-of-00001.parquet \
  --repo-type dataset --revision b74c0d0bf70d2c0bc459be537895cca163007f1a --local-dir "$DATA"
HF_HUB_OFFLINE=1 python -B code4k.py --rebuild "$CKPT" "$DATA"
```
