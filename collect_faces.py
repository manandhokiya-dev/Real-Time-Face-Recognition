import cv2
import os

DATASET_DIR = "dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

person_id=input("Enter a numeric ID for this person(eg. 1): ").strip()
person_name=input("Enter the name of the person(eg. manan): ").strip()

person_folder = os.path.join(DATASET_DIR, f"{person_id}_{person_name}")
os.makedirs(person_folder, exist_ok=True)

print(f"Saving images to: {person_folder}")

face_detection=cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cam=cv2.VideoCapture(0)
if not cam.isOpened():
    print("Could not open webcam")
    exit()

samples_to_collect = 50
count = 0

print("Look at the camera. Collecting images... press 'q' to stop early.")

while count < samples_to_collect:
    ok, frame = cam.read()
    if not ok:
        break

    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces=face_detection.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        count += 1

        face_only = gray[y:y+h, x:x+w]

        file_path = os.path.join(person_folder, f"{count}.jpg")
        cv2.imwrite(file_path, face_only)
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"samples: {count}/{samples_to_collect}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("collecting faces - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print(f"Done. Collected {count} images.")