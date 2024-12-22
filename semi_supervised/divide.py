import os
import shutil
import random

# 원본 이미지 및 라벨 경로 설정
image_folder = 'D:/semi_supervised_2/change_name_new'
label_folder = 'D:/semi_supervised_2/change_name_new/labels'

# 이미지와 라벨을 나눠 저장할 새로운 경로 설정
train_image_folder = 'D:/semi_supervised_2/new_disease/images/train2017'
val_image_folder = 'D:/semi_supervised_2/new_disease/images/val2017'
train_label_folder = 'D:/semi_supervised_2/new_disease/labels/train2017'
val_label_folder = 'D:/semi_supervised_2/new_disease/labels/val2017'

# 새로운 경로가 없으면 생성
os.makedirs(train_image_folder, exist_ok=True)
os.makedirs(val_image_folder, exist_ok=True)
os.makedirs(train_label_folder, exist_ok=True)
os.makedirs(val_label_folder, exist_ok=True)

# 이미지 파일 목록 불러오기
image_files = [f for f in os.listdir(image_folder) if f.endswith('.png')]

# 무작위로 섞은 후 80%와 20%로 분할
random.shuffle(image_files)
split_idx = int(len(image_files) * 0.8)
train_images = image_files[:split_idx]
val_images = image_files[split_idx:]

# 이미지와 라벨 파일을 새로운 경로로 복사
for img_file in train_images:
    shutil.copy(os.path.join(image_folder, img_file), train_image_folder)
    label_file = f"{img_file[:-4]}.txt"
    label_path = os.path.join(label_folder, label_file)
    if os.path.exists(label_path):
        shutil.copy(label_path, train_label_folder)

for img_file in val_images:
    shutil.copy(os.path.join(image_folder, img_file), val_image_folder)
    label_file = f"{img_file[:-4]}.txt"
    label_path = os.path.join(label_folder, label_file)
    if os.path.exists(label_path):
        shutil.copy(label_path, val_label_folder)

print("파일이 성공적으로 분할 및 복사되었습니다.")
