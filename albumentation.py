# horizontal, ElasticTransform, GridDistortion 제외

import cv2
import albumentations as A
import os
import json
from copy import deepcopy
import numpy as np

# 원본 이미지 및 주석 파일 경로 설정
image_path = 'dentex_dataset/origin/quadrant_enumeration_disease/xrays/train_233.png'
annotation_path = 'dentex_dataset/origin/quadrant_enumeration_disease/train_quadrant_enumeration_disease.json'  # 주어진 COCO 데이터셋 JSON 파일

# 증강된 이미지를 저장할 폴더 생성
output_dir = 'augmentated_img_3'
os.makedirs(output_dir, exist_ok=True)

# 증강된 주석을 저장할 JSON 파일 경로 설정
output_annotation_path = os.path.join(output_dir, 'augmentated_img_annotation_3.json')

# 이미지 증강 파이프라인 정의 (ReplayCompose 사용)
transform = A.ReplayCompose([
    A.RandomBrightnessContrast(p=0.2),
    A.Blur(blur_limit=7, p=0.3),
    A.CLAHE(clip_limit=4.0, p=0.7),
    A.RandomGamma(p=0.3),
    A.ColorJitter(p=0.2),
    # A.ElasticTransform(p=0.1),
    # A.GridDistortion(p=0.2),
], bbox_params=A.BboxParams(format='coco', label_fields=['category_id_1', 'category_id_2', 'category_id_3']))

# 이미지와 주석 데이터 읽기
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

with open(annotation_path, 'r') as f:
    coco_data = json.load(f)

# 주석 데이터에서 필요한 부분 추출
annotations = coco_data.get('annotations', [])
images = coco_data.get('images', [])

# 'categories' 키가 없는 경우 기본 값을 설정
categories = coco_data.get('categories', [])

# 증강된 주석 데이터 초기화
augmented_annotations = []
augmented_images = []
applied_transforms = []  # 적용된 증강 연산들을 저장하기 위한 리스트

# numpy 타입을 파이썬 기본 데이터 타입으로 변환하는 함수
def numpy_to_python(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return obj

# 증강된 이미지 및 주석 생성 및 저장
for i in range(10):
    # 원본 이미지 복사
    augmented_image = deepcopy(image)

    # 증강된 주석 데이터를 저장할 리스트 초기화
    new_annotations = []

    # 원본 이미지에 해당하는 모든 주석을 증강
    for annotation in annotations:
        if annotation['image_id'] == 48:  # 특정 이미지 ID에 해당하는 주석만 처리
            # 개별 주석에 대해 증강 적용
            transformed = transform(
                image=augmented_image,
                bboxes=[annotation['bbox']],
                category_id_1=[annotation['category_id_1']],
                category_id_2=[annotation['category_id_2']],
                category_id_3=[annotation['category_id_3']]
            )
            
            # 변환된 바운딩 박스가 있는지 확인
            if len(transformed['bboxes']) == 0:
                print(f"Warning: Transformed bboxes is empty for annotation id {annotation['id']}. Skipping this annotation.")
                continue

            # 증강된 주석 정보 추가
            new_annotation = {
                "iscrowd": annotation['iscrowd'],
                "image_id": i + 1,
                "bbox": transformed['bboxes'][0],
                "segmentation": transformed.get('segmentation', [annotation.get('segmentation', [])])[0],  # 변환된 segmentation 정보 사용
                "category_id_1": annotation['category_id_1'],
                "category_id_2": annotation['category_id_2'],
                "category_id_3": annotation['category_id_3'],  # 병변 정보 유지
                "id": len(augmented_annotations) + 1,
                "area": transformed['bboxes'][0][2] * transformed['bboxes'][0][3]  # bbox의 넓이 계산
            }
            new_annotations.append(new_annotation)

    if len(new_annotations) == 0:
        print(f"Warning: No valid annotations for image {i + 1}. Skipping this image.")
        continue
    
    # 증강된 이미지는 루프 밖에서 한 번만 저장
    augmented_image_bgr = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)  # 저장을 위해 BGR로 변환
    output_image_path = os.path.join(output_dir, f'augmented_image_{i+1}.png')
    cv2.imwrite(output_image_path, augmented_image_bgr)
    print(f'Saved {output_image_path}')

    # 적용된 증강 연산들을 리스트에 저장 (numpy 타입 변환 후)
    applied_transforms.append({
        "image_id": i + 1,
        "transforms": json.loads(json.dumps(transformed.get('replay', {}), default=numpy_to_python))
    })

    # 증강된 이미지 정보 추가
    new_image_info = {
        "height": augmented_image.shape[0],
        "width": augmented_image.shape[1],
        "id": i + 1,
        "file_name": f'augmented_image_{i+1}.png'
    }
    augmented_images.append(new_image_info)

    # 증강된 주석 데이터 저장
    augmented_annotations.extend(new_annotations)

# 새로운 COCO 형식의 주석 데이터 생성
augmented_coco_data = {
    "images": augmented_images,
    "annotations": augmented_annotations,
    "categories": categories  # 기본 값으로 설정된 categories 사용
}

# 증강된 주석 데이터를 JSON 파일로 저장
with open(output_annotation_path, 'w') as f:
    json.dump(augmented_coco_data, f, indent=4)

# 적용된 증강 연산들을 JSON 파일로 저장
transforms_output_path = os.path.join(output_dir, 'applied_transforms.json')
with open(transforms_output_path, 'w') as f:
    json.dump(applied_transforms, f, indent=4)

print(f'Annotations saved to {output_annotation_path}')
print(f'Applied transforms saved to {transforms_output_path}')
