import argparse
import sys
import time
import numpy as np
import os
import cv2
import json

# --- CONFIGURATION ---
CHECKERBOARD = (9, 6) # Inner corners
SQUARE_SIZE_MM = 25.0

def main():
    parser_args = argparse.ArgumentParser(description='Camera Calibration using Checkerboard')
    parser_args.add_argument('--video', required=True, help='Path to checkerboard video')
    parser_args.add_argument('--camera_id', required=True, choices=['left_camera', 'right_camera'], help='Camera ID (left_camera or right_camera)')
    parser_args.add_argument('--out', default='lens_calib.json', help='Path to output JSON file (default: lens_calib.json)')
    args = parser_args.parse_args()

    print(f"Starting calibration for {args.camera_id} using video: {args.video}")

    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(8,5,0)
    # These represent the true 3D coordinates of the checkerboard corners in the world space
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE_MM

    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Could not open video file {args.video}")
        sys.exit(1)

    frame_count = 0
    good_frames = 0
    max_good_frames = 30
    gray_shape = None

    # termination criteria for cornerSubPix
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Reached end of video.")
            break

        frame_count += 1

        # Process every 10th frame
        if frame_count % 10 != 0:
            continue
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray_shape is None:
            gray_shape = gray.shape[::-1]

        # Find the chess board corners
        ret_corners, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

        # If found, add object points, image points (after refining them)
        if ret_corners:
            objpoints.append(objp)

            # Refine corner locations
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
            
            good_frames += 1
            print(f"Found checkerboard in frame {frame_count}. Total good frames: {good_frames}/{max_good_frames}")

            if good_frames >= max_good_frames:
                print(f"Reached {max_good_frames} good frames. Stopping extraction.")
                break

    cap.release()
    # cv2.destroyAllWindows()

    if good_frames == 0:
        print("Error: Could not find any checkerboards in the video.")
        sys.exit(1)

    print("\nCalculating camera calibration... This might take a moment.")
    
    # We calibrate using a standard camera model first. 
    # For fisheye lenses, we might need cv2.fisheye.calibrate, but standard often works well enough 
    # for basic undistortion if we don't need the extreme edges. We will stick to standard for now 
    # as requested, which yields camera_matrix and dist_coeffs.
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray_shape, None, None)

    print("\n--- Calibration Results ---")
    print(f"RMS Re-projection Error: {ret:.4f}")
    if ret > 1.0:
        print("WARNING: RMS error is above 1.0. The calibration might not be very accurate.")
        print("Consider using a better quality video, or ensuring the checkerboard is flat and well-lit.")
    else:
        print("RMS error is good (<= 1.0).")

    print(f"\nCamera Matrix:\n{mtx}")
    print(f"\nDistortion Coefficients:\n{dist}")

    # Prepare data for JSON
    calib_data = {
        "camera_matrix": mtx.tolist(),
        "dist_coeffs": dist.tolist(),
        "rms_error": float(ret)
    }

    # Load existing JSON if it exists to merge
    full_data = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, 'r') as f:
                full_data = json.load(f)
            print(f"\nLoaded existing calibration data from {args.out}")
        except json.JSONDecodeError:
            print(f"Warning: Could not parse existing {args.out}. It will be overwritten.")

    # Merge new data
    full_data[args.camera_id] = calib_data

    # Save back to JSON
    with open(args.out, 'w') as f:
        json.dump(full_data, f, indent=4)
        
    print(f"\nSuccessfully saved calibration for '{args.camera_id}' to {args.out}")

if __name__ == '__main__':
    main()
