import cv2
import numpy as np
import os
import json

DATASET_DIR = "dataset"

face_samples = []
ids = []

id_to_name = {}

for folder_name in os.listdir(DATASET_DIR):

    person_id_str, person_name = folder_name.split("_", 1)
    person_id = int(person_id_str)
    id_to_name[person_id] = person_name

    folder_path = os.path.join(DATASET_DIR, folder_name)

    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)

        gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        face_samples.append(gray_img)
        ids.append(person_id)

print(f"Loaded {len(face_samples)} images for {len(set(ids))} people")

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(face_samples, np.array(ids))

os.makedirs("trainer", exist_ok=True)
recognizer.write("trainer/model.yml")

with open("trainer/id_to_name.json", "w") as f:
    json.dump(id_to_name, f)
print("Labels saved to trainer/id_to_name.json")

print("Model trained and saved to trainer/model.yml")