# speed_bench

Jetson Nano에서 같은 사진 폴더로 모델의 처리 시간, FPS, 메모리를 재는 스크립트입니다.
[야간 보행자·자전거 감지 팀 프로젝트](https://github.com/number6823/alaska-night-detect)에서 PyTorch 모델과 TensorRT FP16 엔진을 비교할 때 썼습니다.

```bash
python3 speed_bench.py --model models/n_f10_all_best.pt --imgsz 640
python3 speed_bench.py --compare bench_out/A_boxes.json bench_out/B_boxes.json
```

- 워밍업 10장을 제외하고 100장을 평균합니다. 사진 읽기 시간은 빼고 `predict`만 잽니다.
- Jetson은 CPU와 GPU가 메모리를 함께 쓰므로 시스템 전체 사용량을 봅니다.
- 모델 파일과 사진은 저장소에 없습니다.

## 측정 결과 (Jetson Nano, 5W, micro-USB)

| 모델 | 입력 | PyTorch FPS | TensorRT FP16 FPS |
|---|---|---|---|
| yolo11n (팀 모델) | 640 | 6.4 | 11.9 |
| yolo11n (팀 모델) | 480 | 9.9 | 17.3 |
| yolo11s | 640 | 3.3 | 5.8 |
| yolo11s | 480 | 5.0 | 9.0 |

같은 조건을 여러 번 잰 경우가 있어 실행마다 값이 조금 다릅니다(yolo11n PyTorch 480은 9.3~9.9).

## 한계

- `--compare`는 `--save`로 저장한 앞쪽 사진(기본 5장)의 박스만 비교합니다. 동작 확인용이며 정확도가 같다는 검증은 아닙니다.
- 카메라 입력부터 경보까지의 끝단 지연은 재지 않습니다.
