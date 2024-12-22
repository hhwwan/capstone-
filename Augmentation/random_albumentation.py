import os
import json
import cv2
import albumentations as A
import random
from albumentations.pytorch import ToTensorV2

# augmented_img 폴더 생성 (이미 존재하면 생성하지 않음)
augmented_image_folder = 'augmented_img'  
os.makedirs(augmented_image_folder, exist_ok=True)

# JSON 파일 경로 설정
json_path = 'dentex_dataset/origin/quadrant_enumeration_disease/train_quadrant_enumeration_disease.json'

# Augmentation 작업 정의
transform = A.Compose([
    A.HorizontalFlip(p=0.5),                    # 좌우 반전
    A.VerticalFlip(p=0.5),                      # 상하 반전
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),  # 색상 및 대비 조정
    A.RandomGamma(gamma_limit=(80, 120), p=0.5),  # 감마 조정
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),  # 가우시안 노이즈 추가
    A.CLAHE(clip_limit=4.0, p=0.3),  # CLAHE (대비 제한적 히스토그램 평활화)
    A.RandomBrightnessContrast(p=0.5),  # 밝기 및 대비 무작위 조정
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),  # 색조, 채도, 밝기 조정
    ToTensorV2()
], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))  # Bbox 변형 고려

# JSON 파일을 로드
with open(json_path, 'r') as f:
    data = json.load(f)

# 새로운 JSON 데이터를 저장할 리스트 초기화
augmented_data = {
    "images": [],
    "annotations": [],
    "categories_1": data["categories_1"],
    "categories_2": data["categories_2"],
    "categories_3": data["categories_3"]
}

# Augmentation을 여러 번 반복
num_augmented_images_per_image = 1  # 각 이미지에 대해 생성할 Augmented 이미지의 수
annotation_id = max(ann['id'] for ann in data['annotations']) + 1

# 전체 이미지 중에서 30%의 이미지를 무작위로 선택
num_images = len(data['images'])
selected_images = random.sample(data['images'], int(0.3 * num_images))

# 모든 이미지에 대해 증강 수행
for image_info in selected_images:
    image_id = image_info['id']
    image_path = os.path.join('dentex_dataset/origin/quadrant_enumeration_disease/xrays', image_info['file_name'])
    image = cv2.imread(image_path)

    # 해당 이미지의 annotation 가져오기
    image_annotations = [ann for ann in data['annotations'] if ann['image_id'] == image_id]

    # BBox 및 카테고리 ID 추출
    bboxes = [ann['bbox'] for ann in image_annotations]
    category_ids = [ann['category_id_1'] for ann in image_annotations]

    # file_name에서 숫자 추출 (예: "train_673.png" -> 673)
    base_file_name = image_info['file_name'].split('.')[0]
    file_number = base_file_name.split('_')[1]

    # 각 이미지에 대해 10번의 증강 수행
    for i in range(num_augmented_images_per_image):
        # Augmentation 적용
        transformed = transform(image=image, bboxes=bboxes, category_ids=category_ids)
        augmented_image = transformed['image']
        transformed_bboxes = transformed['bboxes']

        # Augmented 이미지 저장
        augmented_image_name = f"train_{file_number}_{i}.png"
        augmented_image_path = os.path.join(augmented_image_folder, augmented_image_name)
        cv2.imwrite(augmented_image_path, augmented_image.permute(1, 2, 0).numpy())  # 이미지 저장

        # 이미지 정보 업데이트
        new_image_id = len(augmented_data['images']) + 706
        image_height = image_info['height']
        image_width = image_info['width']
        augmented_data['images'].append({
            "height": image_height,
            "width": image_width,
            "id": new_image_id,
            "file_name": augmented_image_name
        })

        # Annotation 정보 업데이트
        for j, ann in enumerate(image_annotations):
            new_ann = ann.copy()
            new_ann['image_id'] = new_image_id
            new_ann['id'] = annotation_id  # 고유한 annotation ID 설정
            new_ann['bbox'] = transformed_bboxes[j]  # 변형된 bbox 적용
            augmented_data['annotations'].append(new_ann)
            annotation_id += 1  # annotation ID를 1씩 증가

# 수정된 JSON 파일을 하나로 저장
augmented_json_path = os.path.join(augmented_image_folder, "augmented_data.json")
with open(augmented_json_path, 'w') as f:
    json.dump(augmented_data, f, indent=4)

print(f"Augmented images and JSON file have been saved to {augmented_image_folder}")
