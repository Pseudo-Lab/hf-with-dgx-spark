# 공개된 GB10 답변과 KREW가 같은 56문항을 풀면

[BiltIQ의 Qwen 4 공개 평가](https://huggingface.co/biltiqai/Qwen4-35B-A3B-NVFP4/tree/9bc1dab22bda620d0846b2d9d96c153fee1f6b42/evaluation)는 GB10에서 실행한 vLLM BF16과 NVFP4의 문항별 답변과 시간을 제공한다. 같은 질문과 채점기로 정답이 바뀌는 사례를 비교하기 위해 아래 절차를 KREW 실행 전에 정했다.

[세 개 리비전의 가중치 비교](spark-widths.md)는 이 원본과 Tessera 제출판이 출발한 BF16 가중치의 동일성도 확인한다.

## 모델과 입력

- [압축에 쓴 원본](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)과 [KREW 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)는 33개 가중치 파일 중 30개의 SHA-256이 같다. 나머지 세 파일을 두 버전에서 내려받아 1,238개 텐서의 이름, 자료형, 모양과 실제 바이트를 비교했다. **달라진 31개는 모두 MTP**이며 합계 1,717,249,536바이트다. 원본의 `model.*` 1,434개와 `lm_head.weight`는 같다. 압축 후 가중치나 런타임까지 같다는 뜻은 아니다.
- [공개 문항](https://huggingface.co/biltiqai/Qwen4-35B-A3B-NVFP4/blob/9bc1dab22bda620d0846b2d9d96c153fee1f6b42/evaluation/paired-outputs.jsonl)의 GSM8K 40문항과 주문 변경 16문항을 순서대로 사용한다. 이미지가 필요한 차트 12문항은 외부 기록 재채점에만 포함한다. 기존 450문항과 GSM8K 6문항이 겹쳐 6개를 제외한 점수도 함께 계산한다.
- 단일 사용자 메시지, 생각 모드 끔, greedy, 요청 1개, 새 토큰은 수학 1,536개·주문 100개까지 허용한다. 같은 채팅 템플릿에서 계산한 입력 토큰 수는 공개 기록 두 개와 56건 모두 일치했다. 원격 토큰 ID는 공개되지 않았다.
- 원문과 답변을 이 저장소에 복제하지 않는다. 고정한 공개 파일로 외부 정답 136건을 재계산한다. KREW 결과에는 출력 해시, 채점에 필요한 최종값과 형식, 정오를 남긴다.

## 채점과 속도

1. [기준 채점법](https://huggingface.co/biltiqai/Qwen4-35B-A3B-NVFP4/blob/9bc1dab22bda620d0846b2d9d96c153fee1f6b42/recipe/bench.py)에 따라 수학은 답변 끝의 `####` 뒤 숫자, 주문은 코드 블록을 벗긴 뒤 JSON 객체 일치로 채점한다. 마지막 숫자만 본 수학 점수와 코드 블록을 허용하지 않는 주문 점수는 형식 오류 진단용이다. 정답 수와 함께 두 방법 사이에서 얻은 정답과 잃은 정답을 따로 센다.
2. 같은 GB10에서 Transformers BF16, BF16 값을 복원하는 `lossless-plus`, 캘리브레이션 없는 `channel4`를 비교한다. 각 가속 경로의 검증 기준은 각각 Transformers와 MTP를 끈 같은 압축 모델이다. 출력 ID, 전체 FP32 로짓, 최종 캐시가 한 비트라도 다르면 채택하지 않는다. 검증을 별도로 마치고 시간 측정 중에는 기준값을 다시 만들지 않는다.
3. 모델과 텐서가 준비된 뒤 첫 토큰, 요청 전체, 첫 토큰 이후를 잰다. 원본 1회, 각 MTP7 가속 경로 정순·역순 2회로 정했다. 전체 생성 토큰 수를 총 소요 시간으로 나눈 속도와 요청별 `(생성 수 − 1) / (전체 시간 − 첫 토큰 시간)`의 중앙값, 분당 정답을 함께 보고한다. 로컬은 생성 함수 안의 스트리머, 외부는 HTTP 스트림의 첫 내용이 기준이다.
4. [외부 측정 조건](https://huggingface.co/biltiqai/Qwen4-35B-A3B-NVFP4/blob/9bc1dab22bda620d0846b2d9d96c153fee1f6b42/evaluation/summary.json)에 다른 모델의 동시 실행이 포함된다. 외부 수치는 별도로 제시하고, 배속은 같은 장비에서 직접 잰 KREW 경로 사이에서만 계산한다.
