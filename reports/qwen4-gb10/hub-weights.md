# GB10용 Qwen 4에서 4비트가 차지하는 실제 용량

[모델별 크기와 헤더 해시](gb10-01/hub-weights.json) · [파일 단위 검사 코드](../../kernels/gb10-qwen4-lowbit/hub_weights.py) · [무보정 12종과 원본의 정답 및 용량](quantization.md#4비트-한도를-어느-가중치에-적용할까) · [동일 장비에서 실행한 다른 엔진](bloomery.md)

**두 공개 체크포인트에서 BF16 n-gram 표만 40,960,917,504바이트였다.** 두 모델은 모두 라우팅 전문가의 기본 코드를 4비트에 저장한다. 배율 등을 더하면 Chiron은 전문가 가중치당 평균 4.500061비트, Pilcothink는 4.156250비트다. n-gram 표를 포함한 텍스트 매개변수당 평균은 9.125126비트와 8.852410비트다. [KREW Channel4](blend4.md)에서 같은 표에 쓰는 용량은 8,000,179,456바이트다. 표 하나로 32,960,738,048바이트 차이가 난다.

## 실험 조건을 맞추기 전에 무엇을 세나

고정된 두 저장소의 `config.json`, `model.safetensors.index.json`과 116개 파일의 헤더만 읽었다. 헤더의 220,924개 텐서 이름을 색인과 하나씩 대응시키고, 데이터 형식과 크기, 파일에서 시작하고 끝나는 위치, 파일 크기를 대조했다. 40층 × 256전문가 × 3개 투영마다 필요한 코드, 배율, 영점 텐서를 확인했다. 두 공개 모델의 가중치 값이나 추론은 여기서 실행·검증하지 않았다.

| 방식 | 전문가 비트 | 전문가 바이트 | n-gram 바이트 | n-gram을 뺀 텍스트 비트 | 전체 텍스트 바이트 | 전체 텍스트 비트 |
|---|---:|---:|---:|---:|---:|---:|
| [Chiron GB10Hybrid](https://huggingface.co/ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid/blob/deb4af6c90d38a311befb956cfd2d4e61cf19b2f/README.md) | 4.500061 | 18,119,639,040 | 40,960,917,504 | 5.106571 | 63,326,171,424 | 9.125126 |
| [Pilcothink INT4](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/README.md) | 4.156250 | 16,735,272,960 | 40,960,917,504 | 4.674444 | 61,433,581,824 | 8.852410 |
| [KREW P4](microscale.md) | 4.000000¹ | 16,106,127,872 | 8,000,179,456 | 4.448911 | 27,485,079,552 | 3.960524 |
| [KREW Channel4](blend4.md) | 3.842459 | 15,471,784,448 | 8,000,179,456 | 4.304074 | 26,850,736,128 | 3.869117 |
| [KREW expert35](expert-widths.md) | 3.499997 | 14,092,850,688 | 8,000,179,456 | 3.989227 | 25,471,802,368 | 3.670416 |
| [KREW W3](h16-answers.md) | 3.138102 | 12,635,668,480 | 8,000,179,456 | 3.656515 | 24,014,620,160 | 3.460440 |

¹ P4의 두 공유 복원표는 합계 512바이트로 표에서 반올림돼 보이지 않는다. 4비트 이내인지 판단할 때는 정확한 바이트 수를 쓴다.

- 세 비트 수는 각각 전문가 32,212,254,720개, n-gram을 뺀 텍스트 35,037,607,040개, 텍스트 55,518,065,792개 기준이다. 텍스트는 입력·출력 임베딩과 복원 정보를 포함하고, 비전 모듈과 MTP, 등록된 정수 상수 280바이트를 제외했다. KREW는 [로컬 실행에 필요한 가중치와 고정 표](gb10-01/budget-paths.csv)를 세었다. 이 표로 GPU 상주량이나 추론 중 최대 메모리를 추정할 수 없다.
- 두 외부 모델의 전문가 코드는 각각 16,106,127,360바이트다. Chiron은 16개당 FP8 배율 1개에 2,013,265,920바이트, FP32 입력·가중치 배율 두 종류에 각각 122,880바이트가 더 든다. Pilcothink는 FP16 배율 503,316,480바이트와 영점 배열 125,829,120바이트를 더한다. [대칭 설정](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/config.json)에서도 실제 저장된 `qzeros`를 포함했다.
- 52개 [Chiron 파일](https://huggingface.co/ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid/blob/deb4af6c90d38a311befb956cfd2d4e61cf19b2f/model.safetensors.index.json)의 크기는 65,953,062,984바이트다. 이 중 헤더는 16,499,248바이트, MTP는 1,717,249,536바이트다. 64개 [Pilcothink 파일](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/model.safetensors.index.json)은 62,822,347,840바이트이고 헤더가 12,907,080바이트다. `metadata.total_shards`는 63이다. 실제 색인의 `model_extra_tensors.safetensors`에 MTP 텐서 2,343개, 482,716,160바이트가 추가로 있다. 이를 제외한 헤더 외 데이터가 `metadata.total_size`에 해당한다. 64개 파일에서 헤더와 n-gram만 뺀 21,848,523,256바이트는 [제작자가 적은 21.85GB](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/README.md#L20)와 맞는다.

## 제작자가 보고한 속도와 캘리브레이션

| 대상 | 실행 조건 | 제작자의 단일 요청 디코딩 |
|---|---|---:|
| [Chiron](https://huggingface.co/ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid/blob/deb4af6c90d38a311befb956cfd2d4e61cf19b2f/README.md#L138) | 단일 GB10, vLLM, MTP, FP8 KV, BF16 n-gram은 로컬 디스크와 페이지 캐시 사용 | 86.1토큰/초 |
| [Pilcothink](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/README.md#L59) | DGX Spark, llama-benchy, 프리필 2,048토큰, 생성 256토큰, 깊이 0~16,384 | INT4 53.24~54.74토큰/초, 원본 30.61~34.64토큰/초 |

[Chiron의 변환 방법](https://huggingface.co/ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid/blob/deb4af6c90d38a311befb956cfd2d4e61cf19b2f/README.md#L174)은 원래 가중치의 복원 오차로 가중치 배율을 고른다. 이 단계에는 보정 문장이 필요 없다. FP8 활성값 및 KV 캐시에는 164개 표본, 300,729토큰을 썼다. [실행 환경](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-single-dgx-spark-nvfp4-fp8-hybrid-with-mtp-86-tok-s-single-stream-12-sequences-at-262k-context/391329)에서 GPU 상주량은 약 21GiB, MTP 포함 23GiB로 보고했다. 서버에서 디스크 파일을 읽을 때 사용하는 시스템의 페이지 캐시는 별도다.

[Pilcothink의 설정](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/config.json)은 W4A16, 그룹 128, AutoRound, `nsamples=128`, `seqlen=2048`, `iters=200`이다. [모델 카드](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound/blob/11022ce630ace85beb98fa34f954dc6aea9b3cf8/README.md#L24)가 가리키는 원본 버전은 `c06f0c1`이다. KREW 실험의 원본은 [c93e56b](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)이다. 실행기·가중치·요청·초안 조건이 다르다. 이 두 외부 속도로 [KREW 450문항](holdout.md) 대비 배속이나 품질 차이를 계산하지 않았다.

## 값 검산

```bash
python3 -BES kernels/gb10-qwen4-lowbit/hub_weights.py
python3 -BES kernels/gb10-qwen4-lowbit/budget_paths.py
# 선택 사항으로 공개 저장소에서 헤더와 설정을 다시 확인한다.
python3 -BES kernels/gb10-qwen4-lowbit/hub_weights.py --fetch
```

기본 검사는 저장된 요약과 해시, 부분합, 파일 크기를 확인한다. `--fetch`는 고정된 공개 버전의 헤더 구간과 설정·색인을 다시 받아 텐서별 검사를 수행한다. 모든 가중치의 바이트를 받지 않으므로 전체 파일의 LFS 해시는 Hub에 표시된 식별자로만 기록했다. 이 크기 비교로 양자화 후 출력이 일치한다고 판단할 수 없다.
