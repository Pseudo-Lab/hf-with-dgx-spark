# 9B 프리필 측정 방법

[결과와 측정값](../../reports/qwen35-gdn-gb10/README.md) · [원래 실험과 공개한 최소 코드](https://github.com/huggingface/transformers/issues/51544)

## 11월 30일 실행 환경

- DGX Spark 한 대, NVIDIA GB10 SM121, Ubuntu 24.04 aarch64, 드라이버 580.178.04, CUDA 13.0
- Python 3.12.3, PyTorch 2.12.1+cu130, Triton 3.7.1, kernels 0.19.1, PEFT 0.22.0
- [Transformers 9537689](https://github.com/huggingface/transformers/tree/953768968c63bf87295136251f9c0da29386a30e) 소스를 사용했습니다. 로컬 flash-linear-attention과 causal-conv1d는 설치하지 않았습니다.
- [9B 모델 7ac669b](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B/tree/7ac669b8fb476ba926491e3d1c39f9330d68dbed)의 adapter 폴더에서 LoRA를 읽어 병합했습니다. BF16, 배치 1, 무작위 입력, 시드 1 + 입력 길이, 캐시 끔, 마지막 토큰 로짓만 계산했습니다.

## 실행 순서

이 폴더에서 아래 명령을 차례로 실행합니다. 각각 별도 프로세스에서 길이별로 두 번 예열한 뒤 다섯 번 측정합니다.

```bash
python time_gdn_prefill.py --merge-adapter --without-atlas --run-order 1 --jsonl prefill.jsonl
python time_gdn_prefill.py --merge-adapter --run-order 2 --jsonl prefill.jsonl
python time_gdn_prefill.py --merge-adapter --run-order 3 --jsonl prefill.jsonl
python time_gdn_prefill.py --merge-adapter --without-atlas --run-order 4 --jsonl prefill.jsonl
```

각 프로세스는 입력 길이별로 한 줄씩 파일에 추가합니다. 한 실험마다 새 파일명을 사용하세요. 네 번 실행하면 총 12행이며 각 행의 `times_ms`에는 반올림 전 측정값 5개가 들어갑니다. 화면에 표시된 시간 대신 이 값으로 중앙값을 계산하세요. `mode`는 요청한 설정입니다. 실제 커널 호출 여부는 따로 확인해야 합니다. 두 옵션을 생략하면 화면에만 출력합니다.

두 조건에서 모두 Hub 커널을 켜 두고 SM121용 Atlas 매핑 유무만 바꿉니다. 원래 실험에서 추적한 호출은 Atlas-Inference/gdn@531ae67의 forward와 kernels-community/fla@2c095f7의 chunk_gated_delta_rule이었습니다. 정확한 리비전은 [요약 CSV](../../reports/qwen35-gdn-gb10/prefill.csv)에 있습니다.

## 해석 범위

동봉한 스크립트는 #51544의 시간 측정용 최소 예제입니다. 원실험의 호출 추적과 로짓 비교는 포함하지 않습니다. 첫 GDN 층의 모듈 이름만으로는 Hub 함수와 PyTorch 대체 경로를 구분하기 어렵습니다. 새 결과를 등록하기 전에 실제 호출과 리비전을 따로 확인합니다. 스크립트가 Hub 빌드의 SHA를 강제하지 않으므로 리비전이 다르면 별도 실험으로 기록합니다. 이 패키지를 준비하며 GPU로 다시 실행하지는 않았습니다.

## 측정값 비교

[Hugging Face Dataset](https://huggingface.co/datasets/harheem/dgx-spark-kernel-benchmarks)에서 원 실험과 [junejae의 후속 실험](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/e21991d126cfdca42cfc7ba18215920aa6dccfd4/docs/team-review/gdn/README.md)의 프리필 측정값을 확인할 수 있습니다. [Space](https://huggingface.co/spaces/harheem/dgx-spark-kernel-explorer)에서 환경과 입력 길이를 선택하면 각 실행의 분포와 순서별 단축률을 볼 수 있습니다. 두 실험은 커널과 Transformers 버전이 달라 환경별로 구분했습니다.
