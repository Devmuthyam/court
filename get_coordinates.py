import cv2
import numpy as np

# UPDATE THIS PATH
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4"

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Clicked: {x}, {y}")
        # Draw a red circle where you clicked
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        # Display the coordinates on screen
        cv2.putText(img, f"{x},{y}", (x + 10, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow('Calibration - Press Q to Quit', img)

# Load the video
cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not read video.")
    exit()

img = frame
print("--- INSTRUCTIONS ---")
print("1. Click the 4 corners of the LEFT COURT area.")
print("   Order: Top-Left, Top-Right, Bottom-Right, Bottom-Left")
print("2. Click the 4 corners of the RIGHT COURT area.")
print("   Order: Same.")
print("3. Press 'q' to close and copy the numbers from the terminal.")
print("--------------------")

cv2.imshow('Calibration - Press Q to Quit', img)
cv2.setMouseCallback('Calibration - Press Q to Quit', click_event)

cv2.waitKey(0)
cv2.destroyAllWindows()