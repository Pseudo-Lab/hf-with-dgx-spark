# 같은 3.5비트에서 달라지는 것

[Chiron과 Pilcothink의 비트 수 재계산](hub-weights.md) · [공개 서버 비교](spark-panel.md) · [모델별 확률 검증](spark-fidelity.md) · [채널 보호 배분](blend4.md) · [원본 텐서 비교](gb10-01/biltiq/weights.json) · [비트별 개수와 원본 파일 지문](gb10-01/spark-panel/bit350.json)

**DGX Spark에서 초당 369.124토큰을 처리한 [Tessera 0.8.0 제출](https://github.com/Enntity/sparkmodelbench/blob/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-kindlingai-tessera-v080-bit350/entry.json)은 층 단위로 3비트와 4비트를 나눴다.** 같은 배포 이름의 후속 버전은 개별 전문가와 투영에 따라 2·3·4·4.5비트를 혼합한다. 후속 버전의 GB10 성능은 여기서 측정하지 않았다.

## 같은 이름의 두 배포판

공개 실행의 `precision_source`가 가리킨 [구버전의 bit350](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/blob/161790ba2d977a2e954fbef3b63a50f693418761/manifests/exlr8-manifest-bit350.safetensors)과 [v2의 bit350](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/blob/c70d90fe50038aa57c51f7b1ecdb4f73555804e5/manifests/exlr8-manifest-bit350.safetensors)의 헤더를 읽었다. 두 파일에서 층 40개 × 전문가 256개 × 투영 3개의 폭을 복원하고, 원소 1,048,576개인 투영 하나를 1건으로 세었다. 한 투영에 숫자가 하나면 256개 모두 같은 폭이다.

| 비트 | 제출판 게이트 | 상향 | 하향 | v2 게이트 | 상향 | 하향 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 0 | 0 | 120 | 152 | 96 |
| 3 | 5,120 | 5,120 | 5,120 | 5,560 | 6,000 | 5,504 |
| 4 | 5,120 | 5,120 | 5,120 | 2,256 | 2,808 | 3,360 |
| 4.5 | 0 | 0 | 0 | 2,304 | 1,280 | 1,280 |

- 제출판은 20층씩 3·4비트다. v2에서는 층 안에서 세 투영과 모든 전문가의 폭이 같은 경우가 3층이다. 10,240개 전문가 중 세 투영의 폭이 같은 것은 3,871개, 게이트와 상향이 같은 것은 5,210개다.
- 코드만 계산하면 각각 3.500000비트와 3.499740비트, 14,092,861,440바이트와 14,091,812,864바이트다. 차이는 1MiB다. 배율, 사전, 나머지 모델과 실행 시 필요한 캐시는 빠져 있다.
- [v2의 설명](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/blob/c70d90fe50038aa57c51f7b1ecdb4f73555804e5/README.md#held-out-quality-and-calibrated-manifests)은 캘리브레이션한 16가지 배포 구성을 제시한다. 이 설명만으로 [제출판](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/blob/161790ba2d977a2e954fbef3b63a50f693418761/README.md) 제작 과정의 캘리브레이션 여부를 판정하지 않았다.

## 비교에서 통제할 수 있는 범위

[제출판의 BF16 원본](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb)의 33개 가중치 파일이 [BiltIQ의 변환 원본](biltiq.md)과 이름·SHA-256 모두 일치했다. [KREW 원본](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)과도 30개 파일이 같다. 달라진 3개 파일의 텐서 1,238개를 읽어 보니 차이는 MTP 초안 가중치 31개뿐이었다. 본체와 출력층의 원본은 같다. v2의 훈련 이력이나 변환된 전문가가 같다는 근거로 쓸 수는 없다.

공개 서버는 BF16 n-gram 임베딩(PLE)에만 40,960,917,504바이트를 쓴다. 일반 선형층과 출력층에 MXFP8, 캐시에 FP8, 초안에 DFlash2를 쓴다고 신고했다. [8개 동시 요청](gb10-01/spark-panel/receipts.json)에서 369.124토큰/초, 단일 요청에서 129.304토큰/초였으며 별도 과제는 9/12개 통과했다. 서버 측의 NLL은 짧은 문서 1.314151, 긴 코드 0.607979였다. 이 숫자에서 양자화나 개별 커널 하나의 효과를 분리할 수 없다.

KREW [Channel4](blend4.md)는 보정 문장 없이 전문가의 배율과 복원표까지 포함해 3.842459비트다. n-gram 임베딩은 8,000,179,456바이트이고 비전부를 포함한 전체 모델은 27,743,878,904바이트다. 평균 3.965916비트는 전체 가중치 55,964,637,040개로 나눈 값이다. BF16 비전부 893,142,496바이트를 빼면 텍스트만의 평균은 3.869117비트다. 전체 모델의 비트 수와 다른 배포판의 전문가 코드 폭을 한 순위로 매기지 않는다.

다음 실험에서는 기존 W3와 P4의 **동일한 복원값**을 사용하되 배치 선택을 전문가까지 세분화한다. 게이트와 상향은 한 커널로 계산하므로 두 투영에 같은 폭을 쓰고 하향은 따로 고른다. 선택에 캘리브레이션 문장이나 공개 모델의 비트 배치, 평가 데이터의 정답을 쓰지 않는다.

## 검산 방법

[검사기](../../kernels/gb10-qwen4-lowbit/spark_widths.py)는 집계와 배치의 지문을 보관한다. 외부 가중치나 개별 비트 배열은 이 저장소에 포함하지 않는다. `kernels/gb10-qwen4-lowbit`에서 첫 명령으로 저장된 집계를 검산한다. 두 번째 명령은 `huggingface_hub`와 [SparkModelBench](https://github.com/Enntity/sparkmodelbench) 로컬 bare 저장소가 있을 때 실행한다. 공개 Hub에서 두 배포판의 safetensors 헤더와 파일 메타데이터를 다시 읽어 지문을 대조한다.

```bash
python -BES spark_widths.py
python -B spark_widths.py --repo "$SPARK_REPO"
```

## 같은 GB10에서 적용할 배분

[각 전문가의 게이트·상향과 하향에 3·4비트를 따로 배정한 결과](expert-widths.md)에서는 원래 행렬의 수치만 사용했다. 전문가 전체의 배율, 색인과 코드북까지 합친 3.5비트 한도와 Channel4의 실제 가중치 크기 한도를 각각 적용한다.
