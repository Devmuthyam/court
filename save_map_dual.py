import cv2
import argparse
import sys
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Extract Dual Camera Map using OpenCV")
    parser.add_argument("--left", required=True, help="Left video file")
    parser.add_argument("--right", required=True, help="Right video file")
    args = parser.parse_args()

    cap_left = cv2.VideoCapture(args.left)
    cap_right = cv2.VideoCapture(args.right)

    if not cap_left.isOpened() or not cap_right.isOpened():
        print("Error: Could not open one or both video files.")
        sys.exit(1)

    ret_l, frame_l = cap_left.read()
    
    # Seek right video forward by 10s (assuming ~30fps -> 300 frames)
    # or by timestamp
    cap_right.set(cv2.CAP_PROP_POS_MSEC, 10000)
    ret_r, frame_r = cap_right.read()

    if not ret_l or not ret_r:
        print("Error: Could not read frames from videos.")
        sys.exit(1)

    # Resize to the dimensions used in DeepStream muxer/tiler
    width, height = 960, 800
    frame_l_resized = cv2.resize(frame_l, (width, height))
    frame_r_resized = cv2.resize(frame_r, (width, height))

    # Concatenate horizontally (Left then Right)
    combined = np.hstack((frame_l_resized, frame_r_resized))

    out_path = "court_map.jpg"
    cv2.imwrite(out_path, combined)
    print(f"Map Saved to: {out_path}")

    cap_left.release()
    cap_right.release()

if __name__ == '__main__':
    main()
