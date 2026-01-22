# court/homography.py

import json
import cv2
import numpy as np

class HomographyMapper:
    def __init__(self):
        self.H_by_camera = {}

    def load_calibration(self, camera_id, json_path):
        with open(json_path, "r") as f:
            data = json.load(f)

        src = np.array(data["src_pixels"], dtype=np.float32)
        dst = np.array(data["dst_court"], dtype=np.float32)

        H, status = cv2.findHomography(src, dst, method=cv2.RANSAC)
        self.H_by_camera[camera_id] = H

    def pixel_to_court(self, camera_id, pixel_xy):
        H = self.H_by_camera[camera_id]
        px = np.array([[pixel_xy]], dtype=np.float32)
        court_xy = cv2.perspectiveTransform(px, H)
        return tuple(court_xy[0][0])  # (X, Y)