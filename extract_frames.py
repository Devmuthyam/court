import cv2
import os
import argparse
import numpy as np

def extract_frames(video_path, output_dir, num_frames=100, prefix="cam"):
    """Extract evenly spaced frames from a video file."""
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        print(f"Error: Could not read frame count from {video_path}")
        cap.release()
        return
        
    print(f"Opening {video_path} ({total_frames} total frames)")
    
    # If num_frames is 0 or less, extract ALL frames
    if num_frames <= 0:
        step = 1
        num_frames = total_frames
        print(f"Extracting ALL {total_frames} frames...")
    else:
        # Calculate the step size to get exactly num_frames evenly spaced
        step = max(1, total_frames // num_frames)
    
    frames_saved = 0
    current_frame = 0
    
    while current_frame < total_frames and frames_saved < num_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        
        if not ret:
            break
            
        # Optional: Skip blank/black frames if any exist at start/end
        if np.mean(frame) < 10:  
            current_frame += step
            continue
            
        # Save frame with zero-padded number for clean sorting
        filename = f"{prefix}_{frames_saved:03d}.jpg"
        filepath = os.path.join(output_dir, filename)
        
        cv2.imwrite(filepath, frame)
        frames_saved += 1
        current_frame += step
        
        # Print progress less frequently for all frames
        if frames_saved % 500 == 0:
            print(f"  Extracted {frames_saved}/{num_frames} frames...")

    cap.release()
    print(f"Successfully saved {frames_saved} frames to {output_dir}")


def main():
    # --- CONFIGURATION ---
    VIDEO_PATH = "newfootage.mp4"    # Change this to your video file path
    OUT_DIR = "training_frames"      # Directory to save the extracted frames
    NUM_FRAMES = 0                   # Number of frames to extract (0 = Extract ALL frames)
    # ---------------------
    
    print(f"--- Starting Frame Extraction for Roboflow (Frames to extract: {'ALL' if NUM_FRAMES <= 0 else NUM_FRAMES}) ---")
    
    extract_frames(VIDEO_PATH, OUT_DIR, num_frames=NUM_FRAMES, prefix="frame")
    
    print("\nExtraction complete! You can now zip the folder and upload to Roboflow:")
    print(f"  zip -r frames.zip {OUT_DIR}")

if __name__ == "__main__":
    main()
