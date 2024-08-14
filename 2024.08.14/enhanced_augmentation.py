import os
import json
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

# augmented_img 폴더 생성 (이미 존재하면 생성하지 않음)
augmented_image_folder = 'augmented_img13'
os.makedirs(augmented_image_folder, exist_ok=True)

# 이미지와 JSON 파일 경로 설정
image_path = 'images/train_689.png'
json_path = 'annotations/annotation689.json'

# Augmentation 작업 정의 (Bounding Box를 변형하지 않는 색상, 노이즈 등 작업만 포함)
transform = A.Compose([
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),  # 색상 및 대비 조정
    A.RandomGamma(gamma_limit=(80, 120), p=0.5),  # 감마 조정
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),  # 가우시안 노이즈 추가
    A.CLAHE(clip_limit=4.0, p=0.3),  # CLAHE (대비 제한적 히스토그램 평활화)
    A.RandomBrightnessContrast(p=0.5),  # 밝기 및 대비 무작위 조정
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),  # 색조, 채도, 밝기 조정
    ToTensorV2()
])

# 이미지를 로드
image = cv2.imread(image_path)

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
num_augmented_images = 150  # 생성할 Augmented 이미지의 수

annotation_id = 7880

for i in range(num_augmented_images):
    # Augmentation 적용 (Bounding Box는 변형하지 않음)
    transformed = transform(image=image)
    augmented_image = transformed['image']

    # Augmented 이미지를 저장
    ##
    ##
    ##

    augmented_image_name = f"train_{i+2505}.png"
    
    ##
    ##
    ##
    augmented_image_path = os.path.join(augmented_image_folder, augmented_image_name)
    cv2.imwrite(augmented_image_path, augmented_image.permute(1, 2, 0).numpy())

    # 이미지 정보 업데이트
    ##
    ##

    new_image_id = i + 1 + 2505
    
    ##
    ##

    image_height = data['images'][0]['height']
    image_width = data['images'][0]['width']

    augmented_data['images'].append({
        "height": image_height,
        "width": image_width,
        "id": new_image_id,
        "file_name": augmented_image_name
    })

    # Annotation 정보 업데이트 (각 이미지를 위해 고유한 image_id 설정)
    for ann in data['annotations']:
        new_ann = ann.copy()
        new_ann['image_id'] = new_image_id
        new_ann['id'] = annotation_id  # 고유한 annotation ID 설정
        augmented_data['annotations'].append(new_ann)
        annotation_id += 1  # annotation ID를 1씩 증가

# 수정된 JSON 파일을 하나로 저장
augmented_json_path = os.path.join(augmented_image_folder, "augmented_data.json")
with open(augmented_json_path, 'w') as f:
    json.dump(augmented_data, f, indent=4)

print(f"{num_augmented_images} augmented images and JSON file have been saved to {augmented_image_folder}")


# 1. 폴더 이름
# 2. 이미지 이름
# 3. json파일 이름
# 4. annotation_id
# 5. 생성되는 이미지 이름
# 6. 이미지 아이디

# 162
# 233
# 240
# 267
# 306
# 323
# 324
# 395
# 469
# 475
# 496
# 600
# 689

# 705
# 855
# 1005
# 1155
# 1305
# 1455
# 1605
# 1755
# 1905
# 2055
# 2205
# 2355
# 2505

