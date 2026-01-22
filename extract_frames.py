import cv2
import os

# --- Configuration ---
VIDEO_PATH = 'test_rally_cam0.avi'  # The video you just recorded
OUTPUT_ROOT = 'dataset_raw/images/match_01/rally_01'
# ---------------------

def extract_frames():
    # Verify input exists
    if not os.path.exists(VIDEO_PATH):
        print(f"Error: Video file '{VIDEO_PATH}' not found.")
        return

    # Create output directory structure [cite: 114]
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    # Initialize Capture
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_count = 0
    saved_count = 0
    
    print("Starting extraction... Press Ctrl+C to cancel.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Optional: Save every 2nd frame if 120fps generates too much redundant data
        # but for high-speed tracking, sequential frames are usually best.
        
        # Naming convention: 0000.png, 0001.png [cite: 117]
        filename = f"{frame_count:04d}.png"
        output_path = os.path.join(OUTPUT_ROOT, filename)
        
        # Save as PNG to prevent further JPEG compression artifacts [cite: 126]
        cv2.imwrite(output_path, frame)
        
        frame_count += 1
        saved_count += 1
        
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    print(f"Done! Extracted {saved_count} frames to '{OUTPUT_ROOT}'")

if __name__ == "__main__":
    extract_frames()