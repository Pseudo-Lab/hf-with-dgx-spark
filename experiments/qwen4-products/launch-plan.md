# 새 프로세스에서 Qwen 4에 앱 하나를 맡길 때

[제품 세 개를 개발한 실험](plan.md)에서 첫 번째였던 GB10 실험 비교 앱을 골랐다. 첫 작성과 기능 추가, 오류 수정을 요청했던 **동일한 입력 ID 세 개**를 [명령행 생성기](../../kernels/gb10-qwen4-lowbit/generate.py)에 차례로 준다. 새 앱을 더 채점하지 않는다. 기능 추가와 오류 수정 요청에는 그때 전달한 이전 소스가 포함돼 있다. 세 입력은 한 프로세스의 인자로 미리 전달하며 프로그램은 하나씩 처리한다. 현재에 대한 답을 이전 입력으로 제공하거나 다음 요청의 입력을 모델 안에서 합치지 않는다.

## 비교 기준

- 앞서 [코드 수정 실험](edit-plan.md)에서 긴 제안의 수락률과 새 파일에서의 쓰임을 봤다. 이 기록을 보고 고른 실용 설정의 후속 실험이다. 새로운 입력에 대한 일반화 성능 시험으로 해석하지 않는다.
- [CUDA Rust 어휘 선택](pick-plan.md)과 코드 입력 검색을 세 설정에 켠다. A는 `--spark-1024`, B와 C는 나머지 옵션을 유지하고 초안 검증의 상한을 각각 512행과 128행으로 제한한 명령이다. 어휘 크기나 캐시 용량을 줄이지 않는다. 세 설정의 최대 문맥은 32,768이고 출력 한도는 각 6,144토큰이다. 코드 입력 검색을 켠 앞선 12개 의뢰에서 BF16 2,512블록과 W3 2,913블록 중 1,024행을 사용한 수는 0개였다. B에서 동일한 제안 이력을 유지하는지 확인한다. C는 추가 그래프 준비가 줄어드는 대신 긴 코드 제안이 짧아질 수 있다. 이 때문에 바뀌는 제안 이력은 실제 적용 비용의 일부다.
- [실행 순서와 플래그](launch_plan.py)를 고정한다. 원본 가중치를 유지한 BF16에서 A B C C B A, 그 다음 순환 W3에서 A B C C B A를 각각 별도 프로세스로 실행한다. W3의 대화 이력은 그 모델의 원래 개발 때 사용한 것을 쓴다. 모델 간의 시간 차이를 가중치 하나의 효과로 추정하지 않는다.

## 시간을 잰 범위

**주 지표는 새 프로세스를 시작할 때부터 세 번째 응답의 JSON 한 줄 전체가 부모 프로세스에 도착할 때까지**다. 첫 파일 한 개까지, 각 줄의 도착 시각, 종료까지, 내부의 첫 토큰과 생성 시간도 보고한다. 각 설정은 두 번 실행하며 두 실행의 시간 합으로 속도비를 계산한다. 누락된 결과를 추정하거나 더 빠른 반복만 골라 쓰지 않는다.

[실행기](run_launch.py)는 벽시계, `perf_counter_ns`와 `CLOCK_MONOTONIC_RAW`를 읽고, 별도로 GNU `/usr/bin/time`의 %e·%U·%S·%M·%x를 원문으로 남긴다. GNU time의 종료 시점은 마지막 줄이 도착한 뒤에 이루어지는 정리 작업도 포함한다. 같은 장치의 시계들이며 별개 장비의 측정은 아니다. 부모는 시간을 재는 동안 출력 줄을 읽어 보관만 한다. 종료 뒤에 검산하고 UTF-8 JSONL 출력을 그대로 남긴다.

Python과 모듈을 불러오는 시간, 모델과 그래프 준비, 내부 안전 검사, 생성, 디코딩 및 파이프 전송을 포함한다. 측정 전 별도 예시를 생성하지 않는다. 프로그램이 수행하는 자체 준비 검사는 그대로 둔다. 로컬 체크포인트 준비와 W3 변환·파일 해시 계산, 사전에 고정한 입력 ID 작성, 출력 보관 및 브라우저 검사는 제외한다. OS 파일 캐시와 이미 컴파일한 커널은 비우지 않으므로 새 프로세스의 시작 비용을 의미한다.

## 결과 확인

실제 CLI 출력의 모든 생성 ID와 텍스트 바이트를 같은 모델이 처음 반환했던 결과와 대조한다. 모든 시간 측정이 끝난 후 설정마다 별도 프로세스에서 검산한다. 이때만 짧은 준비 요청을 실행한 다음 세 요청을 다시 생성한다. BF16은 원본 Transformers와, W3는 같은 가중치로 한 토큰씩 실행한 결과와 비교한다. 모든 위치의 FP32 어휘 로짓과 최종 캐시 7종의 지문을 확인하고 실제 CLI의 제안·수락 개수, 선택 호출 수와 대조한다. A와 B의 제안 이력이 같은지 따로 비교한다. C는 다른 제안 이력을 허용한다.

전체 재측정은 모델과 빌드의 불변 사본을 사용하며 `pick_plan.ENGINE` 커밋의 네 패키지를 준비한다. 입력 ID는 이 실험의 공개 자료만 사용한다. 실제 개인 입력을 프로세스 인자나 공개 자료로 남기지 않는다.

## 같은 명령 다시 실행하기

입력은 원본과 동일하게 [첫 개발](plan.md)과 [인수인계](handoff-plan.md) 기록에서 읽는다. 플랫폼은 해당 실험과 같은 GB10·Linux·Python 환경이며, `/usr/bin/time`이 필요하다. `ENGINE`은 `pick_plan.ENGINE` 커밋에서 빌드한 깨끗한 체크아웃, `STUDY`는 이 실험 파일이 있는 커밋의 저장소 최상위 폴더다. 모든 경로는 절대 경로로 설정한다. `CKPT`는 고정한 로컬 스냅샷, `W3`는 이전과 같은 W3 캐시, `DATA`는 공개 `gb10-01`, `DEST`와 `LOGS`는 각각 결과와 별도 실행 로그용 빈 폴더다.

```bash
p="$ENGINE/experiments/qwen4-products"
study="$STUDY/experiments/qwen4-products"
low="$ENGINE/kernels/gb10-qwen4-lowbit"
att="$ENGINE/kernels/gb10-qwen4-attention"
rms="$ENGINE/kernels/gb10-rmsnorm-gated"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.756
export PYTHONPATH="$p:$low:$low/torch-ext:$att/torch-ext:$rms/torch-ext:$study"
cd "$p"
for phase in index proof
do
  for profile in bf16 w3
  do
    args=(--engine "$ENGINE" --root "$CKPT" --folder "$DEST" --logs "$LOGS"
          --source "$DATA/products" --updates "$DATA/product-updates")
    if test "$profile" = w3
    then
      args+=(--cached "$W3")
    fi
    values=(0 1 2 3 4 5)
    if test "$phase" = proof
    then
      values=(1024 512 128)
    fi
    for x in "${values[@]}"
    do
      python -PBu "$study/run_launch.py" "$profile" "${args[@]}" "--$phase" "$x" || exit 1
    done
  done
done
```
