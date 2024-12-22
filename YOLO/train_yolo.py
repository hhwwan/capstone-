from ultralytics import YOLO

if __name__ == '__main__' :

    model = YOLO("dentex_yolov8m.yaml", task="detect").load("checkpoints/yolov8m.pt")

    model.train(data="dentex_disease_all_dataset.yaml", 
                epochs=30,
                patience=5,
                lr0=0.00342,
                lrf=0.00816,
                momentum=0.81565,
                weight_decay=0.00051,
                warmup_epochs=5.0,
                warmup_momentum=0.76644,
                box=10.12026,
                cls=0.31623,
                dfl=1.56829,
                hsv_h=0.01337,
                hsv_s=0.6299,
                hsv_v=0.23853,
                degrees=0.0,
                translate=0.06459,
                scale=0.19298,
                shear=0.0,
                perspective=0.0,
                flipud=0.0,
                fliplr=0.49931,
                bgr=0.0,
                mosaic=0.82366,
                mixup=0.0,
                copy_paste=0.0
                # best_75
    )