import cv2
import os
from ultralytics import YOLO

# 모델 경로 
model_path = 'runs/detect/train/weights/best.pt'

# YOLOv8 모델 로드
model = YOLO(model_path)  # best.pt 파일을 직접 로드

class_names = ['Impacted', 'Caries', 'Periapical Lesion', 'Deep Caries']

# 이미지 경로
img = "train_71.png"
image_path = 'dentex_dataset/coco/disease_all/val2017/{0}'.format(img)

# 이미지 읽기
image = cv2.imread(image_path)
original_height, original_width = image.shape[:2]  # 원본 이미지의 크기 저장

# 결과 예측
results = model(image)

# 예측 결과 해석
boxes = results[0].boxes  # 바운딩 박스 객체

# 예측된 바운딩 박스와 클래스가 있을 때만 시각화 수행
if boxes is not None and len(boxes) > 0:
    xyxy = boxes.xyxy.cpu().numpy()  # 바운딩 박스 좌표 (x1, y1, x2, y2)
    scores = boxes.conf.cpu().numpy()  # 각 바운딩 박스의 점수
    classes = boxes.cls.cpu().numpy()  # 각 바운딩 박스의 클래스

    # 예측 결과 그리기
    image_draw = results[0].plot()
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


    # 저장할 폴더 경로
    output_dir = 'practice/'

    # 폴더가 없으면 생성
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 결과 이미지 저장
    output_image_path = os.path.join(output_dir, os.path.basename(image_path))
    cv2.imwrite(output_image_path, image_draw)
    print(f"Image saved at: {output_image_path}")

    # 이미지 크기 조정 및 보기
    display_width = 1490  # 창의 너비
    display_height = 658  # 창의 높이
    resized_image = cv2.resize(image_draw, (display_width, display_height))  # 이미지 크기 조정

    cv2.imshow('{0}'.format(img), resized_image)
    cv2.waitKey(0)  # 무한 대기, 사용자가 키를 누를 때까지
    cv2.destroyAllWindows()  # 모든 OpenCV 창 닫기
else:
    print("No boxes detected")