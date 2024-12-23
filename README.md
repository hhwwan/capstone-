# 캡스톤 디자인
## 주제: YOLOv8을 활용한 파노라마 X-ray 영상 기반의 치과 병변 탐지 및 분류 모델 연구 및 평가
- <b>Team</b>`치아리더`
  
  - <b>정규도</b> 
  - <b>김동환</b>
  - <b>이승엽</b>
  - <b>전수은</b>

## 목차
###### 1. 프로젝트 개요
###### 2. 활용 기술 및 프레임워크
###### 3. 프로젝트 결과
###### 4. 결론

## 1. 프로젝트 개요
### 특징
- **YOLOv8 활용**
- **치아 X-rays 기반**
- **Semi-supervised 활용**

### 프로젝트 진행 배경 및 목적
> 파노라마 X-ray는 치아와 턱뼈의 전반적인 상태를 확인할 수 있는 영상으로, 치과 진단에서 광범위하게 활용되고 있다. 특히 충치, 치근단 병변, 매복치 등 다양한 치과 질환의 진단에 필수적인 영상 촬영 기법이다.
> 하지만 기존의 진단 방식은 영상의 해석에 있어 치과의사의 경험과 전문 지식에 크게 의존하기 때문에, 진단 결과의 일관성과 정확성에 한계가 있을 수 있다
<br>

## 2. 활용 기술 및 프레임워크
### Programming Language
`Python`

### Frontend 
`HTML` `CSS`

### Backend
`flask`

### ML/DL
`YOLOv8`

### Comm & Collab
`Git/Github`
<br>
<br>

## 3. 프로젝트 결과
### python code
<img src="https://github.com/user-attachments/assets/c2f9bbdf-855a-4786-9fe6-2914041c8fa6" width="600" height="400"/><br>
<img src="https://github.com/user-attachments/assets/80ebc642-0c90-4117-8e41-a2e0319d0c97" width="600" height="400"/><br>

### Frontend
<img src="https://github.com/user-attachments/assets/fb86e14e-0389-4567-b31f-080de3b45cea" width="1000" height="400"/><br>
<img src="https://github.com/user-attachments/assets/e66634bc-e94b-4ab0-8344-27d4aa9d060c" width="1000" height="400"/><br>

### Backend
1. Image 선택
2. Image json load
3. 치아 병변 검출
4. 화면 렌더링

### ML/DL
<img src="https://github.com/user-attachments/assets/2933ae78-f7d1-4270-b744-507553e4d443" width="1500" height="180"/><br>

<br>
<br>

## 4. 결론
### 요약
- Impacted, Caries, Periapical Lesion, Deep Caries 총 4개의 병변을 검출
- 치아 X-rays 이미지를 넣으면 그 치아의 병변을 검출해주는 서비스
- 부족한 라벨링 이미지를 보완하기 위해 Semi-supervised 사용

### 논문 등재
- 현재 피드백 중

### 아쉬웠던 점
- 이미지의 부족으로 더 높은 결과를 얻지 못함 하지만 dataset만 충분히 확보가 된다면 높은 성능을 기대 할 수 있음
- YOLO 이외의 다른 ML/DL tool을 사용해보지 못함

