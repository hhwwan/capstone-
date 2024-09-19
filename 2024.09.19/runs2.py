from ultralytics import YOLO
import cv2
import numpy as np
import torch

# 모델 경로 
model_path = 'runs_hwan_new/detect/train/weights/best.pt'

# YOLOv8 모델 로드
model = YOLO(model_path)  # best.pt 파일을 직접 로드

class_names = ['Impacted', 'Caries', 'Periapical Lesion', 'Deep Caries']

# 이미지 경로
img = "train_14.png"
#image_path = 'validation_data/validation_data/quadrant_enumeration_disease/xrays/{0}'.format(img)
image_path = 'dentex_dataset/coco/disease_all/train2017/{0}'.format(img)
################################# 전처리부분
# 이미지 로드 및 전처리
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # 이미지를 grayscale로 로드
original_height, original_width = image.shape[:2]  # 원본 이미지의 크기 저장

# GaussianBlur 적용
image_blurred = cv2.GaussianBlur(image, (5, 5), 0)

# 히스토그램 평활화 적용
image_equalized = cv2.equalizeHist(image_blurred)

# 그레이스케일 이미지를 3채널로 변환
image_rgb = cv2.cvtColor(image_equalized, cv2.COLOR_GRAY2RGB)

# YOLO 모델에 맞는 입력으로 변환 (사이즈 조정)
image_resized = cv2.resize(image_rgb, (640, 640))  # 모델이 기대하는 크기로 조정 (640x640)
image_normalized = image_resized / 255.0  # 0-1 범위로 정규화
image_transposed = image_normalized.transpose(2, 0, 1)  # (H, W, C) -> (C, H, W) 형식으로 변환
image_tensor = torch.from_numpy(image_transposed).unsqueeze(0).float()  # 텐서로 변환하고 배치 차원 추가
################################### 전처리부분
# 예측 수행
with torch.no_grad():
    results = model(image_tensor)  # YOLO 모델의 예측 결과

# 예측 결과 해석
boxes = results[0].boxes  # 바운딩 박스 객체

#confidence_threshold = 0.5
# 예측된 바운딩 박스와 클래스가 있을 때만 시각화 수행
if boxes is not None and len(boxes) > 0:
    xyxy = boxes.xyxy.cpu().numpy()  # 바운딩 박스 좌표 (x1, y1, x2, y2)
    scores = boxes.conf.cpu().numpy()  # 각 바운딩 박스의 점수
    classes = boxes.cls.cpu().numpy()  # 각 바운딩 박스의 클래스

    # 바운딩 박스를 그리기 위해 원본 이미지 크기에 맞게 조정
    image_draw = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)  # 그리기 위해 BGR 이미지로 변환
    scale_x = original_width / 640
    scale_y = original_height / 640

    # 바운딩 박스 그리기 및 텍스트 추가
    for cls, score, box in zip(classes, scores, xyxy):
        print(f"Class: {int(cls)}, Score: {score:.2f}, Box: {box}")
        x1, y1, x2, y2 = map(int, box)
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        label = f" {class_names[int(cls)]} : {score:.2f} "
        color = (0, 0, 0)  # 바운딩 박스 색상 (검정)

        # 바운딩 박스 그리기
        cv2.rectangle(image_draw, (x1, y1), (x2, y2), color, 5)

        # 텍스트 배경 그리기
        q = (x1 + x2) // 2
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(image_draw, (q - (w // 2), y1 - h - 10), (q + (w // 2), y1), color, -1)

        # 텍스트 추가
        cv2.putText(image_draw, label, (q - (w // 2), y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2)

    # 결과 이미지 저장
    output_image_path = 'cv2/{0}'.format(img)
    cv2.imwrite(output_image_path, image_draw)
    print(f"save {output_image_path}")

    # 이미지 크기 조정 및 보기
    display_width = 1490  # 창의 너비
    display_height = 658  # 창의 높이
    resized_image = cv2.resize(image_draw, (display_width, display_height))  # 이미지 크기 조정

    cv2.imshow('{0}'.format(img), resized_image)
    cv2.waitKey(0)  # 무한 대기, 사용자가 키를 누를 때까지
    cv2.destroyAllWindows()  # 모든 OpenCV 창 닫기
else:
    print("No boxes detected")
