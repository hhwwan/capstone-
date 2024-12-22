import json
import re

def remove_whitespace(input_path, temp_path):
    # JSON 파일을 열고 내용을 읽어오기
    with open(input_path, 'r') as file:
        data = json.load(file)  # JSON 데이터를 Python 객체로 변환

    # JSON 데이터를 문자열로 변환 (모든 줄바꿈과 공백 제거)
    data_str = json.dumps(data, separators=(',', ':'))

    # 수정된 JSON 문자열을 임시 파일에 저장
    with open(temp_path, 'w') as file:
        file.write(data_str)

    print(f"Whitespace removed JSON file saved to {temp_path}")

def format_json_spacing(temp_path, output_path):
    # 임시 JSON 파일을 열고 내용을 읽어오기
    with open(temp_path, 'r') as file:
        data_str = file.read()  # 문자열로 읽어오기

    # 쉼표와 콜론 뒤에 공백 추가
    formatted_str = re.sub(r'([,:])', r'\1 ', data_str)

    # 수정된 JSON 문자열을 최종 파일에 저장
    with open(output_path, 'w') as file:
        file.write(formatted_str)

    print(f"Formatted JSON file saved to {output_path}")

# 파일 경로 설정
input_file_path = 'dentex_dataset/origin/quadrant_enumeration_disease/merge_quadrant_enumeration_disease.json'
temp_file_path = 'temp_json.json'
output_file_path = 'dentex_dataset/origin/quadrant_enumeration_disease/final_quadrant_enumeration_disease.json'

# 모든 줄바꿈과 공백 제거
remove_whitespace(input_file_path, temp_file_path)

# 쉼표와 콜론 뒤에 공백 추가
format_json_spacing(temp_file_path, output_file_path)