
import cv2
import numpy as np

class HomographyMapper:
    def __init__(self):
        self.H_by_camera = {}

    def pixel_to_court(self, camera_id, point_pixels):
        """
        Convert (u, v) pixel coordinates to (x, y) court coordinates using the homography matrix
        for the specified camera_id.
        """
        if camera_id not in self.H_by_camera:
            return -1.0, -1.0

        H = self.H_by_camera[camera_id]
        
        # Point needs to be shaped (1, 1, 2) for perspectiveTransform
        # point_pixels = (x, y)
        src_point = np.array([[[point_pixels[0], point_pixels[1]]]], dtype=np.float32)
        
        dst_point = cv2.perspectiveTransform(src_point, H)
        
        # dst_point is also (1, 1, 2)
        x_prime = dst_point[0][0][0]
        y_prime = dst_point[0][0][1]
        
        return x_prime, y_prime
