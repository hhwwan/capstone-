## 객체 감지 데이터셋 준비
# 1. 데이터셋 변환
# process_dataset.py 파일의 각 process... 함수를 실행하여 데이터셋을 기대하는 형식(coco 또는 yolo)으로 변환합니다.
# 이러한 프로세스는 순차적으로 실행되어야 합니다.

## 객체 감지 모델 학습
# 2.사전 학습된 가중치 다운로드
# Swin-Transformer, DINO, YOLO 등 각 모델의 공식 저장소에서 사전 학습된 가중치를 다운로드합니다.
# 공식 저장소와 command_snippets.sh 파일을 참조하여 객체 감지 모델을 학습시킵니다.

## 분할 데이터셋 준비
# 3.분할 데이터셋 생성
# 32-클래스 분할 데이터셋은 원본 데이터셋에서 생성할 수 있습니다.
# 9-클래스 분할 데이터셋은 사분면 감지 모델의 예측 결과에 따라 생성됩니다. 예시로 results/enumeration_dataset_quadrant_predictions.json 파일을 참조합니다.

## 분할 모델 학습
# 4.분할 모델 학습
# command_snippets.sh 파일을 참조하여 분할 모델을 학습시킵니다.

## 예측 실행
# 5.최적의 체크포인트 선택 및 예측 실행
# 각 모델의 최적의 체크포인트를 선택하고 이름을 변경하거나 predict.py 파일의 경로를 수정합니다.
# predict.py 파일을 실행하여 예측을 수행합니다. 예시로 results/abnormal-teeth-detection.json 파일을 참조합니다.
