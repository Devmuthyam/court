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
        
        # Print progress every 20 frames
        if frames_saved % 20 == 0:
            print(f"  Extracted {frames_saved}/{num_frames} frames...")

    cap.release()
    print(f"Successfully saved {frames_saved} frames to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract frames from video files for Roboflow AI annotation.")
    parser.add_argument("--left", type=str, default="left_cam_split.mp4", help="Path to left camera video")
    parser.add_argument("--right", type=str, default="right_cam_split.mp4", help="Path to right camera video")
    parser.add_argument("--outdir", type=str, default="training_frames", help="Directory to save extracted frames")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to extract PER video")
    
    args = parser.parse_args()
    
    print(f"--- Starting Frame Extraction for Roboflow ({args.frames} frames per video) ---")
    
    extract_frames(args.left, args.outdir, num_frames=args.frames, prefix="left")
    extract_frames(args.right, args.outdir, num_frames=args.frames, prefix="right")
    
    print("\nExtraction complete! You can now zip the folder and upload to Roboflow:")
    print(f"  zip -r frames.zip {args.outdir}")

if __name__ == "__main__":
    main()
