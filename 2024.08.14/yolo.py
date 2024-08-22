from ultralytics import YOLO

if __name__ == '__main__' :

    model = YOLO("dentex_yolov8x.yaml", task="detect").load("checkpoints/yolov8x.pt")
    model.train(data="dentex_disease_all_dataset.yaml", epochs=30) 