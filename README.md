# 한국 차량 번호판 · YOLOv8 학습과 OCR 실험

번호판 위치를 찾는 모델을 학습하고, 검출 영역을 잘라 기울기를 보정한 뒤 문자를 읽습니다. [저장된 예시 결과](out_demo/)에서 원본 영역과 보정된 이미지를 비교할 수 있습니다.

## 1. 검출과 문자 판독의 경계

YOLO는 이미지 안의 사각형을 예측합니다. 최종 문자열은 그 영역을 자르고 원근을 보정한 후 OCR 단계에서 선택합니다. 검출 모델의 성능과 문자열 인식 성공률을 따로 기록해야 어느 단계를 개선할지 판단할 수 있습니다.

| 단계 | 코드 또는 출력 |
| --- | --- |
| 검출기 학습 | [train_license_plate.py](train_license_plate.py) |
| 문자 인식까지 실행 | [e2e_korean_plate.py](e2e_korean_plate.py) |
| 번호판 영역과 기울기 확인 | [크롭](out_demo/crops/) · [수평 보정](out_demo/flats/) |
| 인식 결과 검토 | [시각화](out_demo/annotated/) · [CSV](out_demo/results.csv) |

## 2. 학습 데이터와 초기 가중치 준비

학습 데이터와 가중치는 별도로 준비합니다. [학습 스크립트](train_license_plate.py)는 학습 전에 초기 가중치 파일과 데이터 YAML의 존재 여부를 확인합니다.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_license_plate.py --model yolov8n.pt --data "../Korea Car License Plate/data.yaml" --epochs 100 --batch 16 --imgsz 640
```

데이터 YAML의 학습·검증 이미지 경로를 실제 데이터 위치에 맞추세요. 모델과 YAML의 상대 경로는 스크립트가 있는 디렉터리를 기준으로 해석합니다.

## 3. 학습 결과로 OCR 실행

[검출기 의존성](requirements.txt) 외에 Python의 Tesseract 연결 모듈이 필요합니다.

```sh
python -m pip install pytesseract
tesseract --list-langs
```

Tesseract와 한국어·영어 언어 데이터를 준비합니다. 아래 `--weights` 값은 학습 출력 경로에 맞춰 바꾸세요.

```sh
python e2e_korean_plate.py --image samples/example.jpg --weights runs/license_plate_yolov8n/weights/best.pt --device cpu --out out_local
```

## 4. 출력 CSV에서 실패 지점 찾기

| 확인할 열 | 의미 | 다음 확인 항목 |
| --- | --- | --- |
| `bbox_x1`~`bbox_y2`, `conf` | 검출 위치와 신뢰도 | 판 전체가 잘렸는지 확인하고 `--conf`를 조정합니다. |
| `crop_path`, `flat_path` | 원본 크롭과 보정 이미지 | 보정 과정에서 글자가 사라졌는지 비교합니다. |
| `raw`, `text`, `score` | OCR 원문과 최종 후보 | `--lang` 설정과 후보 선택 규칙을 확인합니다. |

여러 파일을 한 번에 평가할 때는 `--image` 대신 `--dir samples`를 사용합니다. 이미지마다 같은 기준으로 결과를 비교할 수 있도록 출력 디렉터리를 구분하세요.

[학습 노트북](model_trainin.ipynb) · [CPU 추론 노트북](license_plate_filtered_cpu.ipynb) · [실행 예시](실행예시.md)
