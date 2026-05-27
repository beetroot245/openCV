# 0527_openCV.py

import os
import shutil
import cv2
from deepface import DeepFace

source_dir = "data"
merge_dir = "face_data"
output_dir = "face_data_ok"

os.makedirs(merge_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

folders = ["Sad", "Angry", "Happy"]

image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

for folder in folders:
    folder_path = os.path.join(source_dir, folder)

    for file_name in os.listdir(folder_path):
        src_path = os.path.join(folder_path, file_name)

        new_name = f"{folder}_{file_name}"
        dst_path = os.path.join(merge_dir, new_name)

        shutil.copy(src_path, dst_path)

print("圖片已合併到 face_data 資料夾")

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

for file_name in os.listdir(merge_dir):

    img_path = os.path.join(merge_dir, file_name)

    img = cv2.imread(img_path)

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        face_img = img[y:y+h, x:x+w]

        try:
            result = DeepFace.analyze(
                img_path=face_img,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="skip"
            )

            emotion = result[0]["dominant_emotion"]

            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                emotion,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        except Exception as e:
            print(f"分析失敗: {file_name}")
            print(e)

    output_path = os.path.join(output_dir, file_name)
    cv2.imwrite(output_path, img)

print("辨識完成，結果已輸出到 face_data_ok")