import os
import json
import random
import shutil
import numpy as np
from PIL import Image,ImageDraw

# 주어진 경로가 존재하지 않을 경우, 해당 경로 생성
def mkdirs(path): 
    if not os.path.exists(path):
        os.makedirs(path) # 디렉토리 생성

# 주어진 경로의 JSON파일을 읽어와 Python 객체로 변환
def load_json(path): 
    with open(path) as f:
        return json.load(f)

# Python 객체를 JSON 형식으로 주어진 경로에 저장    
def save_json(path,data):
    with open(path,"w") as f:
        json.dump(data ,f,indent=4)

# 사분면 데이터를 COCO형식으로 변환
def process_coco_quadrant():
    # JSON 파일을 로드하여 데이터셋을 가져옴
    dataset_json=load_json("dentex_dataset/origin/quadrant/train_quadrant.json")

    # 주어진 JSON 파일을 읽어와서, 이미지와 주석(annotation)을 80%는 학습용(train), 20%는 검증용(val)로 나눔
    image_ids=[x["id"] for x in dataset_json["images"]]
    random.shuffle(image_ids) # 이미지 ID 리스트를 무작위로 섞음
    train_ids=image_ids[:int(len(image_ids)*0.8)]

    train_json={"images":[],"annotations":[],"categories":dataset_json["categories"]}
    val_json={"images":[],"annotations":[],"categories":dataset_json["categories"]}

    mkdirs("dentex_dataset/coco/quadrant/train2017")
    mkdirs("dentex_dataset/coco/quadrant/val2017")

    # 원본 데이터셋의 이미지 정보를 반복하면서 학습용과 검증용으로 분류
    for image in dataset_json["images"]:
        image_filename=image["file_name"]
        if image["id"] in train_ids:
            train_json["images"].append(image)
            shutil.copy(
                f"dentex_dataset/origin/quadrant/xrays/{image_filename}",
                f"dentex_dataset/coco/quadrant/train2017/{image_filename}",
            )

        else:
            val_json["images"].append(image)
            shutil.copy(
                f"dentex_dataset/origin/quadrant/xrays/{image_filename}",
                f"dentex_dataset/coco/quadrant/val2017/{image_filename}",
            )

    # 각 주석(annotation)을 학습용 또는 검증용으로 나누어 JSON 데이터에 추가
    for annotation in dataset_json["annotations"]:
        if annotation["image_id"] in train_ids:
            train_json["annotations"].append(annotation)
        else:
            val_json["annotations"].append(annotation)

    # 학습용과 검증용 주석(annotation)이 저장될 디렉토리를 생성 및 저장
    mkdirs("dentex_dataset/coco/quadrant/annotations")
    save_json("dentex_dataset/coco/quadrant/annotations/instances_train2017",train_json)
    save_json("dentex_dataset/coco/quadrant/annotations/instances_val2017",val_json)

# 치아 번호 데이터를 COCO형식으로 변환
def process_coco_enumeration32():
    dataset_json=load_json("dentex_dataset/origin/quadrant_enumeration/train_quadrant_enumeration.json")

    # 각 주석의 category_id_1과 category_id_2를 기반으로 새로운 categort_id생성
    for annotation in dataset_json["annotations"]:
        category_id_1=annotation["category_id_1"]
        category_id_2=annotation["category_id_2"]

        # 기존의 category_id_1과 category_id_2 제거
        annotation.pop("category_id_1")
        annotation.pop("category_id_2")

        # 새로운 catefory_id를 계산하고 추가
        annotation["category_id"]=category_id_1*8+category_id_2

    # 이미지와 주석을 90%는 학습용(train), 10%는 검증용(val)로 나눔
    image_ids=[x["id"] for x in dataset_json["images"]]
    random.shuffle(image_ids)
    train_ids=image_ids[:int(len(image_ids)*0.9)]

    # 새로운 카테고리 목록 생성 (0부터 31까지 총 32개)
    categories = [{"id": i, "name": str(i + 1), "supercategory": str(i + 1)} for i in range(32)]

    # 학습용 및 검증용 JSON 데이터 초기화
    train_json = {"images": [], "annotations": [], "categories": categories}
    val_json = {"images": [], "annotations": [], "categories": categories}

    # 학습용 및 검증용 디렉토리 생성
    mkdirs("dentex_dataset/coco/enumeration32/train2017")
    mkdirs("dentex_dataset/coco/enumeration32/val2017")

    # 이미지를 학습용과 검증용으로 나누어 디렉토리에 복사
    for image in dataset_json["images"]:
        image_filename = image["file_name"]
        if image["id"] in train_ids:
            train_json["images"].append(image)
            shutil.copy(
                f"dentex_dataset/origin/quadrant_enumeration/xrays/{image_filename}",
                f"dentex_dataset/coco/enumeration32/train2017/{image_filename}",
            )
        else:
            val_json["images"].append(image)
            shutil.copy(
                f"dentex_dataset/origin/quadrant_enumeration/xrays/{image_filename}",
                f"dentex_dataset/coco/enumeration32/val2017/{image_filename}",
            )

    # 각 주석(annotation)을 학습용 또는 검증용으로 나누어 JSON 데이터에 추가
    for annotation in dataset_json["annotations"]:
        if annotation["image_id"] in train_ids:
            train_json["annotations"].append(annotation)
        else:
            val_json["annotations"].append(annotation)

    # 학습용과 검증용 주석(annotation)이 저장될 디렉토리를 생성 및 저장
    mkdirs("dentex_dataset/coco/enumeration32/annotations")
    save_json("dentex_dataset/coco/enumeration32/annotations/instances_train2017.json", train_json)
    save_json("dentex_dataset/coco/enumeration32/annotations/instances_val2017.json", val_json)

# 질병 데이터를 COCO형식으로 변환
def process_coco_disease():
    dataset_json=load_json("dentex_dataset/origin/quadrant_enumeration_disease/train_quadrant_enumeration_disease.json")

    # 각 주석에서 category_id_3만 남기고 _id_1과 _id_2를 제거하여 새로운 category_id로 설정
    for annotation in dataset_json["annotations"]:
        category_id_3=annotation["category_id_3"]

        # 기존의 category_id_1, category_id_2, category_id_3 삭제
        annotation.pop("category_id_1")
        annotation.pop("category_id_2")
        annotation.pop("category_id_3")

        # 새로운 category_id를 category_id_3로 설정
        annotation["category_id"]=category_id_3

        # 이미지와 주석을 80%는 학습용(train), 20%는 검증용(val)로 나눔
        image_ids=[x["id"] for x in dataset_json["images"]]
        random.shuffle(image_ids)
        train_ids=image_ids[:int(len(image_ids)*0.8)]
        
        # 새로운 카테고리 목록 정의
        categories = [
            {"id": 0, "name": "Impacted", "supercategory": "Impacted"},
            {"id": 1, "name": "Caries", "supercategory": "Caries"},
            {"id": 2, "name": "Periapical Lesion", "supercategory": "Periapical Lesion"},
            {"id": 3, "name": "Deep Caries", "supercategory": "Deep Caries"},
        ]

        # 학습용 및 검증용 데이터를 저장할 JSON 구조를 초기화
        train_json={"images":[],"annotations":[],"categories":categories}
        val_json={"images":[],"annotations":[],"categories":categories}

        mkdirs("dentex_dataset/coco/disease/train2017")
        mkdirs("dentex_dataset/coco/disease/val2017")

        # 각 이미지를 학습용 또는 검증용으로 나누어 해당 디렉토리에 복사하고, JSON 데이터에도 추가
        for image in dataset_json["images"]:
            image_filename = image["file_name"]
            if image["id"] in train_ids:
                train_json["images"].append(image)
                shutil.copy(
                    f"dentex_dataset/origin/quadrant_enumeration_disease/xrays/{image_filename}",
                    f"dentex_dataset/coco/disease/train2017/{image_filename}",
                )
            else:
                val_json["images"].append(image)
                shutil.copy(
                    f"dentex_dataset/origin/quadrant_enumeration_disease/xrays/{image_filename}",
                    f"dentex_dataset/coco/disease/val2017/{image_filename}",
                )

        # 각 주석(annotation)을 학습용 또는 검증용으로 나누어 JSON 데이터에 추가
        for annotation in dataset_json["annotations"]:
            if annotation["image_id"] in train_ids:
                train_json["annotations"].append(annotation)
            else:
                val_json["annotations"].append(annotation)

        # 학습용과 검증용 주석(annotation)이 저장될 디렉토리를 생성 및 저장
        mkdirs("dentex_dataset/coco/disease/annotations")
        save_json("dentex_dataset/coco/disease/annotations/instances_train2017.json", train_json)
        save_json("dentex_dataset/coco/disease/annotations/instances_val2017.json", val_json)

# 질병 데이터를 전체 데이터셋으로 COCO형식으로 변환
def process_coco_disease_all():

    # JSON 파일 train_quadrant_enumeration_disease.json을 읽어와 dataset_json 변수에 저장합니다.
    dataset_json = load_json(
        "dentex_dataset/origin/quadrant_enumeration_disease/train_quadrant_enumeration_disease.json"
    )

    # 모든 데이터를 학습용과 검증용으로 복사하여 저장
    for annotation in dataset_json["annotations"]:
        category_id_3=annotation["category_id_3"]

        # 기존의 category_id_1, category_id_2, category_id_3 삭제
        annotation.pop("category_id_1")
        annotation.pop("category_id_2")
        annotation.pop("category_id_3")

        # 새로운 category_id를 category_id_3로 설정
        annotation["category_id"]=category_id_3

    # 새로운 카테고리 목록 정의
    categories = [
        {"id": 0, "name": "Impacted", "supercategory": "Impacted"},
        {"id": 1, "name": "Caries", "supercategory": "Caries"},
        {"id": 2, "name": "Periapical Lesion", "supercategory": "Periapical Lesion"},
        {"id": 3, "name": "Deep Caries", "supercategory": "Deep Caries"},
    ]

    # 새로운 JSON 데이터를 저장할 구조를 초기화합니다. images, annotations, categories를 설정
    result_json={
        "images":dataset_json["images"],
        "annotations":dataset_json["annotations"],
        "categories":categories
    }

    mkdirs("dentex_dataset/coco/disease_all/train2017")
    mkdirs("dentex_dataset/coco/disease_all/val2017")

    # 모든 이미지를 학습용(train2017) 및 검증용(val2017) 디렉토리로 복사합니다. shutil.copytree는 디렉토리 전체를 복사
    shutil.copytree(
        "dentex_dataset/origin/quadrant_enumeration_disease/xrays",
        "dentex_dataset/coco/disease_all/train2017",
        dirs_exist_ok=True
    )

    shutil.copytree(
        "dentex_dataset/origin/quadrant_enumeration_disease/xrays",
            "dentex_dataset/coco/disease_all/val2017",
            dirs_exist_ok=True,
        )

    #  학습용과 검증용 주석(annotation)이 저장될 디렉토리를 생성 및 저장
    mkdirs("dentex_dataset/coco/disease_all/annotations")
    save_json("dentex_dataset/coco/disease_all/annotations/instances_train2017.json", result_json)
    save_json("dentex_dataset/coco/disease_all/annotations/instances_val2017.json", result_json)        

# COCO형식의 바운딩 박스를 YOLO형식으로 변환
# 이미지 크기(size)와 바운딩 박스(box)를 입력으로 받아 YOLO 형식의 박스 좌표로 변환
def convert_box_coco_to_yolo(size, box):

    # 반환값은 YOLO 형식의 바운딩 박스로 (cx, cy, w, h) 형태이며, 이 값들은 0과 1 사이의 값으로 정규화
    """
    convert box from coco format to yolo format,
    size: (width, height)
    box: (x, y, w, h), unnormalized
    return: (cx, cy, w, h), normalized
    """

    # dw와 dh는 이미지 폭과 높이에 대한 역수
    dw = 1.0 / (size[0])
    dh = 1.0 / (size[1])
    # cx와 cy는 바운딩 박스의 중심 좌표
    cx = box[0] + box[2] / 2.0
    cy = box[1] + box[3] / 2.0
    # w와 h는 원래의 폭과 높이
    w = box[2]
    h = box[3]
    # cx, cy, w, h 값을 0과 1 사이의 값으로 정규화하고 소수점 여섯째 자리까지 반올림
    cx = round(cx * dw, 6)
    w = round(w * dw, 6)
    cy = round(cy * dh, 6)
    h = round(h * dh, 6)
    return (cx, cy, w, h)

# COCO형식으로 처리된 질병 데이터를 YOLO형식으로 변환
# 이미지와 주석을 YOLO 형식의 디렉토리에 복사하고, 주석 파일을 YOLO 형식으로 변환하여 저장
def process_yolo_disease_all():
    """
    convert labels to yolo format,
    copy data to yolo directory.
    this function uses the result of process_coco_disease_all()
    """

    # COCO 형식의 학습 데이터 JSON 파일을 불러옴, 이 JSON 파일에는 이미지와 주석 데이터가 포함
    dataset_json = load_json("dentex_dataset/coco/disease_all/annotations/instances_train2017.json")

    # 원본 COCO 이미지 디렉토리와 YOLO 형식의 이미지 및 레이블 디렉토리를 정의
    coco_image_dir = "dentex_dataset/coco/disease_all/train2017"

    yolo_image_dir_train = "dentex_dataset/yolo/disease_all/images/train2017"
    yolo_image_dir_val = "dentex_dataset/yolo/disease_all/images/val2017"
    yolo_label_dir_train = "dentex_dataset/yolo/disease_all/labels/train2017"
    yolo_label_dir_val = "dentex_dataset/yolo/disease_all/labels/val2017"

    # YOLO 형식의 이미지 및 레이블 디렉토리를 만듦
    mkdirs(yolo_image_dir_train)
    mkdirs(yolo_image_dir_val)
    mkdirs(yolo_label_dir_train)
    mkdirs(yolo_label_dir_val)

    # 질병 카테고리 이름을 정의
    category_names = [
        "Impacted",
        "Caries",
        "Periapical Lesion",
        "Deep Caries",
    ]

    # 카테고리 이름을 classes.txt 파일에 쓰고, 이를 검증 디렉토리로 복사, YOLO 형식에서는 classes.txt 파일이 각 클래스의 이름을 정의
    with open(f"{yolo_label_dir_train}/classes.txt", "w") as f:
        f.write("\n".join(category_names))
    shutil.copy(
        f"{yolo_label_dir_train}/classes.txt",
        f"{yolo_label_dir_val}/classes.txt",
    )

    # 각 이미지를 COCO 디렉토리에서 YOLO의 학습 및 검증 이미지 디렉토리로 복사
    for image in dataset_json["images"]:
        image_filename = image["file_name"]

        shutil.copy(
            f"{coco_image_dir}/{image_filename}",
            f"{yolo_image_dir_train}/{image_filename}",
        )
        shutil.copy(
            f"{coco_image_dir}/{image_filename}",
            f"{yolo_image_dir_val}/{image_filename}",
        )

        label_filename = image_filename[:-4] + ".txt"

        # 해당 이미지에 대한 주석을 YOLO 형식으로 변환하여 작성
        with open(f"{yolo_label_dir_train}/{label_filename}", "w") as f:
            for annotation in dataset_json["annotations"]:
                if annotation["image_id"] == image["id"]:
                    # 각 주석(annotation)에 대해 바운딩 박스(bbox)를 가져오고, 이를 convert_box_coco_to_yolo 함수를 사용해 YOLO 형식으로 변환
                    box = annotation["bbox"]
                    box = convert_box_coco_to_yolo((image["width"], image["height"]), box)
                    f.write(f"{annotation['category_id']} {' '.join(map(str, box))}\n")

        # 학습 레이블 파일을 검증 레이블 디렉토리로 복사
        shutil.copy(
            f"{yolo_label_dir_train}/{label_filename}",
            f"{yolo_label_dir_val}/{label_filename}",
        )

# 학습용과 검증용으로 나뉜 질병 데이터를 YOLO 형식으로 변환
# process_coco_disease()와 process_yolo_disease_all()의 결과를 사용하여 YOLO 형식으로 변환
def process_yolo_disease():
    """
    split disease dataset into train and val.
    this function uses the result of process_coco_disease() and process_yolo_disease_all()
    """
    # 학습 및 검증 데이터 JSON 파일을 불러옴, 이 JSON 파일에는 이미지와 주석 데이터가 포함
    train_json = load_json("dentex_dataset/coco/disease/annotations/instances_train2017.json")
    val_json = load_json("dentex_dataset/coco/disease/annotations/instances_val2017.json")

    # YOLO 형식의 학습 및 검증 이미지 및 레이블 디렉토리를 정의
    yolo_image_dir_train = "dentex_dataset/yolo/disease/images/train2017"
    yolo_image_dir_val = "dentex_dataset/yolo/disease/images/val2017"
    yolo_label_dir_train = "dentex_dataset/yolo/disease/labels/train2017"
    yolo_label_dir_val = "dentex_dataset/yolo/disease/labels/val2017"

    # YOLO 형식의 이미지 및 레이블 디렉토리를 만듦
    mkdirs(yolo_image_dir_train)
    mkdirs(yolo_image_dir_val)
    mkdirs(yolo_label_dir_train)
    mkdirs(yolo_label_dir_val)

    # YOLO 형식의 원본 이미지 및 레이블 디렉토리를 정의, 이는 process_yolo_disease_all() 함수의 결과
    yolo_image_src_dir = "dentex_dataset/yolo/disease_all/images/train2017"
    yolo_label_src_dir = "dentex_dataset/yolo/disease_all/labels/train2017"

    # 학습 이미지와 레이블을 YOLO 형식의 학습 디렉토리로 복사
    for image in train_json["images"]:
        image_filename = image["file_name"]

        shutil.copy(
            f"{yolo_image_src_dir}/{image_filename}",
            f"{yolo_image_dir_train}/{image_filename}",
        )

        label_filename = image_filename[:-4] + ".txt"

        shutil.copy(
            f"{yolo_label_src_dir}/{label_filename}",
            f"{yolo_label_dir_train}/{label_filename}",
        )

    # 검증 이미지와 레이블을 YOLO 형식의 검증 디렉토리로 복사
    for image in val_json["images"]:
        image_filename = image["file_name"]

        shutil.copy(
            f"{yolo_image_src_dir}/{image_filename}",
            f"{yolo_image_dir_val}/{image_filename}",
        )

        label_filename = image_filename[:-4] + ".txt"

        shutil.copy(
            f"{yolo_label_src_dir}/{label_filename}",
            f"{yolo_label_dir_val}/{label_filename}",
        )

# 치아 번호 데이터를 세그멘테이션 마스크 형식으로 변환
# 각 이미지에 대한 마스크 생성, 주어진 주석 정보를 기반으로 폴리곤을 그려 마스크를 저장
def process_seg_enumeration32():
    """
    draw segmentation masks for enumeration32
    """
    # train_quadrant_enumeration.json 파일을 읽어와서 dataset_json 변수에 저장
    dataset_json = load_json("dentex_dataset/origin/quadrant_enumeration/train_quadrant_enumeration.json")

    # 마스크와 X-ray 이미지를 저장할 디렉토리를 만듦
    mkdirs("dentex_dataset/segmentation/enumeration32/masks")
    mkdirs("dentex_dataset/segmentation/enumeration32/xrays")

    image_names = []
    # 각 이미지 정보에서 파일 이름을 추출하여 image_names 리스트에 추가
    for image_info in dataset_json["images"]:
        image_names.append(image_info["file_name"])

        # 각 이미지를 읽어오고, 동일한 크기의 빈 마스크 이미지를 생성
        # ImageDraw.Draw 객체를 사용하여 마스크에 그림을 그릴 준비
        image = Image.open(f"dentex_dataset/origin/quadrant_enumeration/xrays/{image_info['file_name']}")
        mask = Image.new("L", image.size)
        draw = ImageDraw.Draw(mask)

        # 이미지 ID와 일치하는 주석을 찾아, 세분화(segmentation) 좌표를 가져와 다각형(polygon) 형태로 마스크에 그림, 각 주석의 카테고리 ID를 사용하여 마스크에 레이블을 채웁
        for annotation in dataset_json["annotations"]:
            if annotation["image_id"] == image_info["id"]:
                points = np.array(annotation["segmentation"]).reshape(-1, 2)
                points = [tuple(point) for point in points]
                # draw polygon, fill with label 1~32
                draw.polygon(points, fill=annotation["category_id_1"] * 8 + annotation["category_id_2"] + 1)

        # 생성된 마스크를 저장하고, 원본 이미지를 새 디렉토리에 복사
        mask.save(f"dentex_dataset/segmentation/enumeration32/masks/{image_info['file_name']}")
        shutil.copy(
            f"dentex_dataset/origin/quadrant_enumeration/xrays/{image_info['file_name']}",
            f"dentex_dataset/segmentation/enumeration32/xrays/{image_info['file_name']}",
        )

    # 이미지 이름 리스트를 JSON 파일로 저장
    save_json("dentex_dataset/segmentation/enumeration32/image_names.json", image_names)

# 32개의 클래스 마스크를 9개의 클래스로 변환
# 특정 사분면에 해당하는 클래스는 1~8로 변환하고, 나머지는 9로 변환
def convert_mask_32_to_9(mask: np.ndarray, quadrant: int) -> np.ndarray:
    """
    convert mask from 32 classes to 9 classes,
    when a foreground label belongs to quadrant, it is converted to 1~8,
    when a foreground label does not belong to quadrant, it is converted to 9
    """
    # quadrant 값이 0, 1, 2, 3 중 하나인지 확인, 만약 그렇지 않으면 오류를 발생, 이는 유효한 사분면 값을 보장
    assert quadrant in [0, 1, 2, 3]

    # 입력된 마스크 배열을 복사하여 mask_out이라는 새 배열을 생성, 원본 배열을 변경하지 않고 변환 작업을 수행하기 위함
    mask_out = mask.copy()
    # 원본 마스크 배열에서 값이 0이 아닌 모든 요소를 9로 설정
    mask_out[mask != 0] = 9

    # 1부터 8까지의 값을 순회, 각 값 i는 새로운 9개 클래스 중 하나를 의미
    for i in range(1, 9):
        # i + quadrant * 8는 원본 32개 클래스 중 현재 사분면에서 해당 클래스의 레이블을 계산
        mask_out[mask == (i + quadrant * 8)] = i

    return mask_out

# 사분면 예측 결과를 기반으로 치아 번호 세그멘테이션 마스크를 생성
# 주어진 예측 결과 파일을 사용하여 이미지와 마스크를 잘라내고, 32개의 클래스에서 9개의 클래스로 변환하여 저장
def process_seg_enumeration9(quadrant_prediction_path: str):
    """
    draw segmentation masks for enumeration9
    quadrant_prediction_path: path to quadrant prediction json file, obtained by quadrant detection model
        see results/enumeration_dataset_quadrant_predictions.json for example
    this function uses the result of process_seg_enumeration32()
    """

    # 주어진 JSON 파일 경로에서 사분면 예측 데이터를 로드
    quadrant_predictions = load_json(quadrant_prediction_path)
    # 사분면 예측 데이터를 새로운 레이블로 변환하기 위한 매핑을 정의, quadrant_remap은 원본 사분면 예측 값을 새로운 값으로 매핑, [예를 들어, 예측 값 0은 1로 변환] 이는 예측 카테고리 이름이 서로 다르기 때문에 필요함
    quadrant_remap = {
        0: 1,
        1: 0,
        2: 2,
        3: 3,
    }  # remap because category names are different between quadrant and quadrant_enumeration/quadrant_enumeration_disease -> "사분면(quadrant)과 사분면 열거/quadrant_enumeration_disease 사이의 카테고리 이름이 다르기 때문에 재매핑(remap)합니다."
    # 이 문장은 카테고리 ID의 매핑을 변경하는 이유를 설명합니다. 두 데이터 세트(사분면 데이터 세트와 사분면 열거 데이터 세트) 간에 사용되는 카테고리 이름이나 ID가 다를 수 있기 때문에, 서로 다른 카테고리 ID를 일치시키기 위해 매핑을 변경한다는 의미
    mkdirs("dentex_dataset/segmentation/enumeration9/masks")
    mkdirs("dentex_dataset/segmentation/enumeration9/xrays")

    image_names = []
    # quadrant_predictions 리스트에 있는 각 예측 결과를 순회
    for prediction_result in quadrant_predictions:
        # 현재 예측 결과에서 이미지 파일의 이름을 추출, 예를 들어, "image1.png"와 같은 파일 이름
        file_name = prediction_result["file_name"]

        # 세분화 작업을 위한 원본 이미지와 마스크를 로드
        image = Image.open(f"dentex_dataset/segmentation/enumeration32/xrays/{file_name}")
        image = np.array(image)
        mask = Image.open(f"dentex_dataset/segmentation/enumeration32/masks/{file_name}")
        mask = np.array(mask)

        # prediction_result에서 예측된 사분면 정보를 기반으로 이미지를 자름
        for i in range(len(prediction_result["instances"]["classes"])):
            # 현재 인덱스 i의 사분면 클래스를 가져옴, 이 클래스는 quadrant_remap 사전을 사용하여 새 ID로 변환
            quadrant_id = prediction_result["instances"]["classes"][i]
            quadrant_id = quadrant_remap[quadrant_id]
            # 현재 인덱스 i의 바운딩 박스(bbox) 좌표를 가져옴, 바운딩 박스는 사분면을 나타내며, [x_min, y_min, x_max, y_max] 형태이고, 좌표를 정수형으로 변환
            bbox = prediction_result["instances"]["boxes"][i]
            bbox = list(map(int, bbox))

            # 자른 이미지의 파일 이름을 생성, 자른 이미지 파일 이름을 image_names 리스트에 추가
            cropped_image_name = f"{file_name[:-4]}_quadrant_{quadrant_id}.png"
            image_names.append(cropped_image_name)

            # 바운딩 박스를 사용하여 이미지를 자름, image_crop은 image 배열에서 지정된 영역을 자른 부분
            image_crop = image[bbox[1] : bbox[3], bbox[0] : bbox[2]]
            Image.fromarray(image_crop).save(f"dentex_dataset/segmentation/enumeration9/xrays/{cropped_image_name}")

            # 바운딩 박스를 사용하여 마스크를 자름, mask_crop은 mask 배열에서 지정된 영역을 자른 부분
            mask_crop = mask[bbox[1] : bbox[3], bbox[0] : bbox[2]]
            mask_crop = convert_mask_32_to_9(mask_crop, quadrant_id)
            Image.fromarray(mask_crop).save(f"dentex_dataset/segmentation/enumeration9/masks/{cropped_image_name}")

    save_json("dentex_dataset/segmentation/enumeration9/image_names.json", image_names)

# 순서대로 실행
if __name__ == "__main__":
    process_coco_quadrant()
    process_coco_enumeration32()
    process_coco_disease()
    process_coco_disease_all()
    process_yolo_disease_all()
    process_yolo_disease()
    process_seg_enumeration32()
    process_seg_enumeration9("results/enumeration_dataset_quadrant_predictions.json")#여기다시해야댐
