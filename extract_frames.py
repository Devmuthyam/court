import cv2
import os

# --- Configuration ---
VIDEO_PATH = 'input_rally.mp4'  # Name of your downloaded file
OUTPUT_ROOT = 'dataset_raw/images/match_01/rally_01'
# ---------------------

def extract_frames():
    if not os.path.exists(VIDEO_PATH):
        print(f"Error: Video file '{VIDEO_PATH}' not found.")
        return

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_count = 0
    saved_count = 0
    
    print("Starting extraction...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Resize to 1280x720 if the downloaded video is 4K or huge
        # frame = cv2.resize(frame, (1280, 720))

        filename = f"{frame_count:04d}.png"
        output_path = os.path.join(OUTPUT_ROOT, filename)
        cv2.imwrite(output_path, frame)
        
        frame_count += 1
        saved_count += 1

    cap.release()
    print(f"Done! Extracted {saved_count} frames to '{OUTPUT_ROOT}'")

if __name__ == "__main__":
    extract_frames()