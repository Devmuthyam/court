# test_camera.py
import cv2

cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture(2)
cap = cv2.VideoCapture(4)
cap = cv2.VideoCapture(6)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Camera Test", frame)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()
