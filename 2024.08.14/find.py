import json

# JSON 파일 경로
json_path = 'C:/Users/Yeop/Desktop/Folders/capstone/origin/training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json'

# JSON 파일을 열고 내용을 읽어오기
with open(json_path, 'r') as f:
    data = json.load(f)  # JSON 데이터를 파싱하여 Python 객체로 변환

# category_id_3가 2인 image_id를 추출
image_ids_2 = [ann['image_id'] for ann in data['annotations'] if ann['category_id_3'] == 2]
image_ids_1 = [ann['image_id'] for ann in data['annotations'] if ann['category_id_3'] == 1]

# 중복 제거
unique_image_ids_2 = list(set(image_ids_2))
unique_image_ids_1 = list(set(image_ids_1))

# unique_image_ids_1에 있는 것들을 unique_image_ids_2에서 제거
unique_image_ids_2 = list(set(unique_image_ids_2) - set(unique_image_ids_1))

# 리스트를 정렬
unique_image_ids_2.sort()

# 추출된 image_id 출력
print("Unique image_ids with category_id_3 == 2 (excluding those in category_id_3 == 1):", unique_image_ids_2)
