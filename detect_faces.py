import cv2
face_detection=cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cam=cv2.VideoCapture(0)

if not cam.isOpened():
    print("Could not open webcam")
    exit()

while True:
    ok, frame = cam.read()
    if not ok:
        break

    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces=face_detection.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()