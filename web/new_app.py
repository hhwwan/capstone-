#http://localhost:5000/
#http://127.0.0.1:5000/
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
import cv2
import torch
from ultralytics import YOLO
import numpy as np

# YOLO 모델 로드
model_path = 'runs_2/runs/detect/train/weights/best.pt'  # 모델 경로
model = YOLO(model_path)  # best.pt 파일을 로드

# 클래스 이름
class_names = ['Impacted', 'Caries', 'Periapical Lesion', 'Deep Caries']

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# 업로드된 파일이 이미지인지 확인
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# 홈 페이지 및 파일 업로드 폼
@app.route('/')
def upload_form():
    return render_template('upload.html')

# 파일 업로드 및 분석 수행
@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # 이미지 로드 및 전처리
        image = cv2.imread(filepath)  # 이미지를 grayscale로 로드
        # 예측 수행
        with torch.no_grad():
            results = model(image)

        # 결과 처리
        boxes = results[0].boxes
        
        if boxes is not None and len(boxes) > 0:
            # 정확도 0.35 이상만 필터링
            filtered_boxes = []
            scores = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy()
            
            for box, score, cls in zip(boxes, scores, classes):
                if score >= 0.35:
                    filtered_boxes.append((box, score, cls))
            
            if filtered_boxes:
                # 필터링된 바운딩 박스와 클래스 정보 처리
                image_draw = image.copy()
                print(filename)
                for box, score, cls in filtered_boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])  # 바운딩 박스 좌표
                    label = f"{class_names[int(cls)]} : {score:.2f}"
                    print(label)

                    # 바운딩 박스 그리기
                    color = (230, 230, 250)
                    cv2.rectangle(image_draw, (x1, y1), (x2, y2), color, thickness=3)
                    cv2.putText(
                        image_draw, 
                        label, 
                        (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        1, 
                        (230, 230, 250), 
                        thickness=2
                    )

                # 결과 이미지 저장
                output_image_path = os.path.join('static', filename)
                cv2.imwrite(output_image_path, image_draw)

                return render_template('result.html', filename=filename)
            else:
                return "No boxes detected with confidence >= 0.35"
        
        else:
            return "No boxes detected"
    
    return redirect(request.url)

# 이미지 표시
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename))

if __name__ == "__main__":
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    app.run(debug=True)