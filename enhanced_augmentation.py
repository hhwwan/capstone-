import cv2
import albumentations as A
import os
import json
from copy import deepcopy

# 원본 이미지 및 주석 파일 경로 설정
image_path = 'train_01.png'
annotation_path = 'annotation.json'  # 주어진 COCO 데이터셋 JSON 파일

# 증강된 이미지를 저장할 폴더 생성
output_dir = 'augmentated_img'
os.makedirs(output_dir, exist_ok=True)

# 증강된 주석을 저장할 JSON 파일 경로 설정
output_annotation_path = os.path.join(output_dir, 'augmentated_img_annotation.json')

# 이미지 증강 파이프라인 정의
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Blur(blur_limit=7, p=0.3),
    A.CLAHE(clip_limit=4.0, p=0.7),
    A.RandomGamma(p=0.3),
    A.ColorJitter(p=0.2),
    A.ElasticTransform(p=0.1),
    A.GridDistortion(p=0.2),
], bbox_params=A.BboxParams(format='coco', label_fields=['category_id']))

# 이미지와 주석 데이터 읽기
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

with open(annotation_path, 'r') as f:
    coco_data = json.load(f)

# 주석 데이터에서 필요한 부분 추출
annotations = coco_data['annotations']
categories = coco_data['categories']
images = coco_data['images']

# 증강된 주석 데이터 초기화
augmented_annotations = []
augmented_images = []

# 증강된 이미지 및 주석 생성 및 저장
for i in range(200):
    # 원본 이미지 및 주석 데이터 복사
    augmented_image = deepcopy(image)
    annotation = deepcopy(annotations[0])
    
    # 증강 적용
    transformed = transform(image=augmented_image, bboxes=[annotation['bbox']], category_id=[annotation['category_id']])
    
    # 증강된 이미지 저장
    augmented_image_bgr = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)  # 저장을 위해 BGR로 변환
    output_image_path = os.path.join(output_dir, f'augmented_image_{i+1}.png')
    cv2.imwrite(output_image_path, augmented_image_bgr)
    print(f'Saved {output_image_path}')
    
    # 증강된 이미지 정보 추가
    new_image_info = {
        "height": augmented_image.shape[0],
        "width": augmented_image.shape[1],
        "id": i + 1,
        "file_name": f'augmented_image_{i+1}.png'
    }
    augmented_images.append(new_image_info)
    
    # 증강된 주석 정보 추가
    new_annotation = {
        "iscrowd": annotation['iscrowd'],
        "image_id": i + 1,
        "bbox": transformed['bboxes'][0],
        "segmentation": [],  # segmentation은 이 예제에서는 생략합니다.
        "category_id": annotation['category_id'],
        "id": i + 1,
        "area": transformed['bboxes'][0][2] * transformed['bboxes'][0][3]  # bbox의 넓이 계산
    }
    augmented_annotations.append(new_annotation)

# 새로운 COCO 형식의 주석 데이터 생성
augmented_coco_data = {
    "images": augmented_images,
    "annotations": augmented_annotations,
    "categories": categories
}

# 증강된 주석 데이터를 JSON 파일로 저장
with open(output_annotation_path, 'w') as f:
    json.dump(augmented_coco_data, f, indent=4)

print(f'Annotations saved to {output_annotation_path}')
