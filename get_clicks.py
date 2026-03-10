import cv2
import numpy as np

# Load the map you just saved
IMAGE_PATH = "court_map.jpg"
img = cv2.imread(IMAGE_PATH)

if img is None:
    print(f"ERROR: Could not find {IMAGE_PATH}")
    print("Make sure you ran 'python3 save_map.py' first!")
    exit()

print("---------------------------------------------------------")
print("INSTRUCTIONS:")
print("1. Click the Top-Left Corner")
print("2. Click the Top-Right Corner")
print("3. Click the Bottom-Left Corner")
print("4. Click the Bottom-Right Corner")
print("5. Press any key to finish.")
print("---------------------------------------------------------")

# List to store clicks
points = []

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Clicked: {x}, {y}")
        points.append((x, y))
        
        # Draw a red circle so you see where you clicked
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(img, str(len(points)), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.imshow('Court Map', img)

cv2.imshow('Court Map', img)
cv2.setMouseCallback('Court Map', click_event)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n\nCOPY THIS LIST BELOW:")
print(points)