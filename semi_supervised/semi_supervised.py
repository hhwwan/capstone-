
import os
import json
import torch
from ultralytics import YOLO  # YOLOv5 train 모듈 (YOLOv8 사용 시 yolov8 패키지로 변경)

# JSON 파일을 로드하는 함수
def load_json(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)

# JSON 파일을 저장하는 함수
def save_json(json_path, data):
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)

# YOLO 예측 파일을 COCO 형식으로 변환하는 함수
def yolo_to_coco(image_folder, yolo_txt_folder, yolo_to_coco_label_mapping):
    """
    YOLO 형식의 라벨 파일을 COCO 형식의 JSON 파일로 변환합니다.
    """
    coco_data = {
        "images": [],
        "annotations": []
        #"categories": []
    }
    
    # COCO 카테고리 정보 추가
    for coco_id, coco_label in yolo_to_coco_label_mapping.items():
        coco_data["categories"].append({
            "id": coco_id,
            "name": coco_label
        })
    
    annotation_id = 1
    image_id = 1
    
    # 이미지 파일을 하나씩 처리
    for image_file in os.listdir(image_folder):
        if image_file.endswith(".jpg") or image_file.endswith(".png"):
            image_path = os.path.join(image_folder, image_file)
            image_width, image_height = 1920, 1080  # 이미지 크기를 실제로 불러와야 함
            
            # 이미지 메타데이터 COCO 형식으로 추가
            coco_data["images"].append({
                "id": image_id,
                "file_name": image_file,
                "width": image_width,
                "height": image_height
            })
            
            # YOLO 라벨 파일 읽기
            yolo_label_file = os.path.join(yolo_txt_folder, image_file.replace(".jpg", ".txt").replace(".png", ".txt"))
            if os.path.exists(yolo_label_file):
                with open(yolo_label_file, 'r') as f:
                    lines = f.readlines()
                    
                    for line in lines:
                        yolo_data = line.strip().split()
                        yolo_class_id = int(yolo_data[0])
                        coco_category_id = yolo_to_coco_label_mapping[yolo_class_id]
                        
                        # YOLO 형식의 바운딩 박스를 COCO 형식으로 변환
                        x_center, y_center, width, height = map(float, yolo_data[1:5])
                        x_min = (x_center - width / 2) * image_width
                        y_min = (y_center - height / 2) * image_height
                        width *= image_width
                        height *= image_height
                        
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id_3": coco_category_id,
                            "bbox": [x_min, y_min, width, height],
                            "area": width * height,
                            "iscrowd": 0
                        })
                        annotation_id += 1
            
            image_id += 1
    
    return coco_data

def generate_pseudo_labels(model, image_folder, output_txt_folder):
    """
    YOLOv8 모델을 사용하여 라벨이 없는 데이터셋에 대해 예측을 수행하고,
    그 결과를 라벨 파일(.txt)로 저장합니다.
    """
    predictions = model.predict(source=image_folder, save=True, save_txt=True, conf=0.5, project=output_txt_folder)
    
    return predictions  # 예측 결과 반환

# 기존 라벨 데이터와 가짜 라벨 데이터를 결합하는 함수
def combine_real_and_fake_labels(real_json_path, fake_json_path, confidence_threshold=0.5):
    """
    기존 라벨 데이터와 가짜 라벨 데이터를 결합합니다.
    """

    # 1. 기존 라벨 데이터를 불러옵니다.
    real_dataset = load_json(real_json_path)
    
    # 2. 가짜 라벨 데이터를 불러옵니다.
    fake_dataset = load_json(fake_json_path)
    
    # 3. 결합할 새로운 데이터 구조를 만듭니다.
    combined_dataset = {
        "images": real_dataset["images"],
        "annotations": real_dataset["annotations"]
        #"categories": real_dataset["categories"]
    }
    
    # 4. 가짜 라벨 데이터를 신뢰도 기준으로 필터링
    for fake_annotation in fake_dataset["annotations"]:
        if fake_annotation.get("score", 1.0) >= confidence_threshold:
            combined_dataset["annotations"].append(fake_annotation)
    
    # 5. 가짜 라벨 이미지 추가 (기존 이미지 중복 방지)
    existing_image_ids = {image["id"] for image in real_dataset["images"]}
    
    for fake_image in fake_dataset["images"]:
        if fake_image["id"] not in existing_image_ids:
            combined_dataset["images"].append(fake_image)
    
    return combined_dataset

# JSON 데이터셋 저장
def save_combined_dataset(combined_dataset, save_path):
    save_json(save_path, combined_dataset)

# YOLO 학습을 수행하는 함수
# def train_yolo_model(data_config_path, model='yolov5s.pt', epochs=100, batch_size=16):
#     """
#     YOLO 모델을 학습하는 함수.
#     Args:
#     - data_config_path: 학습에 사용할 데이터셋의 경로 (yaml 파일 경로)
#     - model: 사용할 YOLO 모델 (기본값: 'yolov5s.pt')
#     - epochs: 학습할 에폭 수
#     - batch_size: 배치 사이즈
#     """
#     train.run(data=data_config_path, 
#               cfg=model, 
#               epochs=epochs, 
#               batch_size=batch_size)
    
def semi_supervised_training(labeled_data_config, unlabeled_image_folder, epochs=100, batch_size=16, pseudo_epochs=50, pseudo_confidence=0.5):
    """
    세미-슈퍼바이즈드 러닝을 통해 YOLOv8 모델을 학습하는 함수.
    1. 먼저 라벨이 있는 데이터를 사용해 지도학습을 진행.
    2. 라벨이 없는 데이터를 통해 가짜 라벨(pseudo-label)을 생성.
    3. 가짜 라벨을 사용해 추가 학습을 진행.

    Args:
    - labeled_data_config: 라벨이 있는 데이터셋의 경로 (yaml 파일 경로)
    - unlabeled_image_folder: 라벨이 없는 이미지 데이터셋 폴더 경로
    - model_path: 사용할 YOLOv8 모델의 경로 (기본값: 'yolov8s.pt')
    - epochs: 라벨이 있는 데이터셋으로 학습할 에폭 수
    - pseudo_epochs: 가짜 라벨 데이터로 학습할 에폭 수
    - pseudo_confidence: 가짜 라벨을 생성할 때 사용할 신뢰도 기준
    """
    
    # 1단계: YOLOv8 모델 불러오기
    model = YOLO("yolov8m.pt")  # YOLOv8 모델을 불러옴
    
    # 2단계: 라벨이 있는 데이터로 먼저 학습 진행 (지도학습)
    print("Step 1: Training on labeled data...")
    model.train(data=labeled_data_config, epochs=100)
    
    # 모델이 라벨이 있는 데이터로 학습된 후, 해당 모델을 사용하여 라벨이 없는 데이터에 대해 예측 수행
    trained_model_path = 'runs/detect/train/weights/best.pt'  # 라벨이 있는 데이터 학습 후 생성된 모델의 경로
    
    # 3단계: 라벨이 없는 데이터에 대해 가짜 라벨 생성 (pseudo-labeling)
    print("Step 2: Generating pseudo labels for unlabeled data...")
    pseudo_labels_folder = "pseudo_labels"
    os.makedirs(pseudo_labels_folder, exist_ok=True)
    generate_pseudo_labels(model=YOLO(trained_model_path), image_folder=unlabeled_image_folder, output_txt_folder=pseudo_labels_folder)
    
    # 4단계: 가짜 라벨을 COCO 형식으로 변환하여 결합된 데이터셋 생성
    print("Step 3: Combining labeled and pseudo-labeled data...")
    
    # YOLO 형식에서 COCO 형식으로 변환
    yolo_to_coco_label_mapping = {
        0: 1,  # YOLO 클래스 ID 0 -> COCO 클래스 ID 1 (예시)
        1: 2,  # YOLO 클래스 ID 1 -> COCO 클래스 ID 2 (예시)
        2: 2,
        3: 3
    }
    
    pseudo_coco_labels = yolo_to_coco(unlabeled_image_folder, pseudo_labels_folder, yolo_to_coco_label_mapping)
    pseudo_json_path = "pseudo_labels/instances_pseudo.json"
    save_json(pseudo_json_path, pseudo_coco_labels)
    
    real_json_path = "dentex_dataset/origin/quadrant_enumeration_disease/train_quadrant_enumeration_disease.json"
    combined_json_path = "dentex_dataset/coco/combined/annotations/instances_train2017_combined.json"
    
    # 결합된 데이터셋 생성
    combined_dataset = combine_real_and_fake_labels(real_json_path, pseudo_json_path, confidence_threshold=pseudo_confidence)
    save_combined_dataset(combined_dataset, combined_json_path)
    
    # 5단계: 결합된 데이터셋으로 추가 학습 진행
    combined_data_config_path = "semi_supervised.yaml"
    print("Step 4: Training on combined labeled and pseudo-labeled data...")
    model.train(data=combined_data_config_path, epochs=5)



if __name__ == "__main__":
    # 라벨이 있는 데이터셋 yaml 경로
    labeled_data_config = "dentex_disease_all_dataset.yaml"
    
    # 라벨이 없는 이미지 데이터셋 폴더 경로
    unlabeled_image_folder = "dentex_dataset/origin/unlabelled/xrays"
    
    # 세미-슈퍼바이즈드 러닝 학습 시작
    semi_supervised_training(labeled_data_config=labeled_data_config, 
                             unlabeled_image_folder=unlabeled_image_folder,
                              
                             epochs=50, 
                              
                             pseudo_epochs=50, 
                             pseudo_confidence=0.5)