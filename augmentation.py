import cv2
import albumentations as A
import os
from matplotlib import pyplot as plt

# 이미지 불러오기
image_path = 'train_01.png'
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 증강된 이미지를 저장할 폴더 생성
output_dir = 'augmentated_img'
os.makedirs(output_dir, exist_ok=True)

# 이미지 증강 파이프라인 정의
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Blur(blur_limit=7, p=0.3),
    A.CLAHE(clip_limit=4.0, p=0.7),
])

# 10장의 증강된 이미지 생성 및 저장
for i in range(100):
    augmented_image = transform(image=image)['image']
    augmented_image_bgr = cv2.cvtColor(augmented_image, cv2.COLOR_RGB2BGR)  # 저장을 위해 BGR로 변환
    output_path = os.path.join(output_dir, f'augmented_image_{i+1}.png')
    cv2.imwrite(output_path, augmented_image_bgr)
    print(f'Saved {output_path}')

# 원본 이미지와 증강된 이미지 시각화 (첫 번째 증강된 이미지만)
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(image)
ax[0].set_title('Original Image')
ax[0].axis('off')
augmented_image = transform(image=image)['image']
ax[1].imshow(augmented_image)
ax[1].set_title('Augmented Image')
ax[1].axis('off')
plt.show()
