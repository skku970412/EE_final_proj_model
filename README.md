# 한국 차량 번호판 · YOLOv8 학습과 OCR 실험

번호판 위치를 찾는 모델을 학습하고, 검출 영역을 잘라 기울기를 보정한 뒤 문자를 읽습니다. [저장된 예시 결과](out_demo/)에서 원본 영역과 보정된 이미지를 비교할 수 있습니다.

| 단계 | 코드 또는 출력 |
| --- | --- |
| 검출기 학습 | [train_license_plate.py](train_license_plate.py) |
| 문자 인식까지 실행 | [e2e_korean_plate.py](e2e_korean_plate.py) |
| 번호판 영역과 기울기 확인 | [크롭](out_demo/crops/) · [수평 보정](out_demo/flats/) |
| 인식 결과 검토 | [시각화](out_demo/annotated/) · [CSV](out_demo/results.csv) |

## 검출기 학습

학습 데이터와 가중치는 별도로 준비합니다. [학습 스크립트](train_license_plate.py)는 학습 전에 초기 가중치 파일과 데이터 YAML의 존재 여부를 확인합니다.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_license_plate.py --model yolov8n.pt --data "../Korea Car License Plate/data.yaml" --epochs 100 --batch 16 --imgsz 640
```

데이터 YAML의 학습·검증 이미지 경로를 실제 데이터 위치에 맞추세요. 모델과 YAML의 상대 경로는 스크립트가 있는 디렉터리를 기준으로 해석합니다.

## 한 장씩 결과 확인하기

Tesseract와 한국어·영어 언어 데이터를 준비합니다. 아래 `--weights` 값은 학습 출력 경로에 맞춰 바꾸세요.

```sh
python e2e_korean_plate.py --image samples/example.jpg --weights runs/license_plate_yolov8n/weights/best.pt --device cpu --out out_local
```

여러 파일을 처리할 때는 `--image` 대신 `--dir samples`를 사용합니다. 박스가 비어 있으면 검출 임곗값 `--conf`를, 위치가 맞는데 문자가 틀리면 보정 이미지와 `--lang` 설정을 확인합니다.

[학습 노트북](model_trainin.ipynb) · [CPU 추론 노트북](license_plate_filtered_cpu.ipynb) · [실행 예시](실행예시.md)
