import cv2
import os
import json

with open("trainer/id_to_name.json", "r") as f:
    raw = json.load(f)
    id_to_name = {int(k): v for k, v in raw.items()}

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/model.yml")

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Could not open webcam")
    exit()

print("Press 'q' to quit.")

while True:
    ok, frame = cam.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_only = gray[y:y + h, x:x + w]

        person_id, distance = recognizer.predict(face_only)

        CONFIDENCE_THRESHOLD = 70  

        if distance <= CONFIDENCE_THRESHOLD:
            name = id_to_name.get(person_id, "Unknown")
            label = f"{name} ({round(distance)})"
            color = (0, 255, 0)  
        else:
            label = "Unknown"
            color = (0, 0, 255) 

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()