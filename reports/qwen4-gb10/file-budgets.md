# 3비트라고 쓰인 Qwen 4 파일을 받으면 몇 바이트일까

[세 저장소의 버전·파일 길이·해시](gb10-01/file-budgets/snapshots.json) · [바이트 단위 집계](gb10-01/file-budgets/summary.json) · [검산 코드](../../kernels/gb10-qwen4-lowbit/file_budgets.py) · [같은 GB10의 속도와 정답 비교](matchup.md)

**전문가의 명목 비트 수만으로 다운로드 크기를 예측하기 어렵다.** 예를 들어 [Basalt STQ 3.000](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt/blob/9133916afef6cf2fd73791e877feac3214545860/README.md)은 모델 카드의 전문가 부분이 11.39GiB이고, Hub에서 받는 파일은 26.56GiB다. [Hadrian Single-GPU](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Single-GPU-Aether/blob/6ef954557d4c2f0eeb2ff9f219215aebe9e9aa27/README.md)의 전문가 평균은 3.102비트이고 파일은 26.56GiB다. 둘 다 가중치 외의 정보가 함께 들어간다.

## 같은 분모로 비교한 공개 파일

[기준 Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 [전체 파라미터 집계](../../kernels/gb10-qwen4-lowbit/budgets.py)는 55,964,637,040개다. 이 중 32,212,254,720개는 라우팅되는 전문가에, 20,480,458,752개는 n-gram 표에 있다. 모델 이름의 35B를 분모로 쓰지 않는다.

마지막 열은 **파일 바이트 × 8 ÷ 55,964,637,040**이다. 기준 파라미터 수로 환산한 전송량이다. 각 파일의 내부 정밀도, 포함한 모듈의 범위, 실제 GPU 메모리나 초당 토큰 수를 이 열에서 추론할 수 없다. 파일 헤더, 정렬, 사전 등의 오버헤드를 빼지 않았다. 별도 초안이나 토크나이저는 합산하지 않았다.

| 배포 파일 | 바이트 | GiB | 기준 파라미터당 비트 |
| --- | ---: | ---: | ---: |
| [GetAwen VQ64](https://huggingface.co/GetAwen/Qwen4-35B-A3B-VQ64-GGUF/blob/a6a9a30fa884105010f45925684efd495cf59151/README.md) | 21,073,592,320 | 19.626 | 3.012415 |
| VQ64와 선택적 복원 파일 | 23,086,874,624 | 21.501 | 3.300209 |
| [Basalt STQ 2.500](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt/blob/9133916afef6cf2fd73791e877feac3214545860/README.md) | 26,504,945,146 | 24.685 | 3.788813 |
| Basalt STQ 2.750 | 27,511,578,109 | 25.622 | 3.932709 |
| Basalt STQ 3.000 | 28,514,016,766 | 26.556 | 4.076005 |
| [Hadrian Single-GPU](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Single-GPU-Aether/blob/6ef954557d4c2f0eeb2ff9f219215aebe9e9aa27/README.md) | 28,513,992,557 | 26.556 | 4.076001 |

- [GetAwen](https://huggingface.co/GetAwen/Qwen4-35B-A3B-VQ64-GGUF/blob/a6a9a30fa884105010f45925684efd495cf59151/README.md)의 기본 파일은 하나다. 선택적으로 더하는 복원 파일은 2,013,282,304바이트이고 초안 모델과 구별해야 한다. 제작자는 전문가마다 `imatrix`로 보정했다고 밝혔다.
- [Basalt](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt/blob/9133916afef6cf2fd73791e877feac3214545860/README.md)와 [Hadrian](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Single-GPU-Aether/blob/6ef954557d4c2f0eeb2ff9f219215aebe9e9aa27/README.md)의 제작자는 헤시안을 써서 보정했다고 설명한다. 카드는 각각 별도의 평가를 보고한다. 이 세 저장소에서 추론을 재실행하지 않았고, 여기의 파일을 보정 데이터가 필요 없는 방법으로 분류하지 않았다.
- 비교한 것은 지정한 파일의 바이트 수와 Hub에 게시된 SHA-256 메타데이터다. 본문 전체를 다시 내려받아 로컬에서 해시를 계산한 검증과 다르다. 각 카드 내용은 별도로 내려받아 해시를 대조했다.

## KREW에서 실제로 제한하는 양

KREW는 [전문가와 n-gram 표의 저장 방식](trellis-plan.md)을 선택할 때 **가중치**의 합을 제한했다. 코드 외에 배율, 열별 계수, 사전과 나머지 모델 파라미터를 포함한다. `state_dict`에 있는 추가 버퍼 280바이트, 파일 헤더, 실행 시 만들어지는 작업 공간은 이 표에서 제외했다. 입력 문장이나 정답을 읽지 않고 원본 행렬 통계로 배분한다.

| 가중치 예산 | 바이트 | GiB | 기준 파라미터당 비트 |
| --- | ---: | ---: | ---: |
| `trellis-small` | 18,320,927,584 | 17.063 | 2.618929 |
| `trellis-fit3` | 20,971,890,528 | 19.532 | 2.997877 |
| `trellis-mid` | 24,907,762,656 | 23.197 | 3.560500 |

`trellis-fit3`의 전문가 코드는 10,703,863,808바이트이고 전문가 메타데이터는 555,990,016바이트다. 여기에 n-gram 표 5,440,121,984바이트와 다른 가중치 4,271,914,720바이트를 더했다. 전체 3비트 한도 20,986,738,890바이트에서 **14,848,362바이트**가 남는다. 파일 전송량과 가중치 예산의 차이가 있으므로 위 표와의 차이만으로 압축 우위를 판정하지 않는다.

## 다시 계산하기

처음 두 명령은 네트워크, 모델 가중치와 GPU가 필요 없다. 마지막 명령만 `huggingface_hub`를 사용한다. 공개 버전에 대해 익명으로 파일 목록과 모델 카드만 읽는다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES file_budgets.py
python3 -BES test_file_budgets.py
python -B file_budgets.py --hub
```
