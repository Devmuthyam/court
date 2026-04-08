"""
HomographyMapper — pixel-to-court coordinate transformation.

Moved from court/homography.py. API is identical; import path changes to
src.geometry.homography. The court/ package is kept as a shim during migration.

Performance: cv2.perspectiveTransform is a C-extension call with a pre-allocated
numpy array. No per-call overhead beyond the transform itself.
"""
from __future__ import annotations

import cv2
import numpy as np


class HomographyMapper:
    """
    Maps pixel coordinates to court coordinates (feet) via homography matrices.

    One matrix per camera, stored in H_by_camera[cam_id].
    Matrices are computed offline via calibration and loaded at startup.
    """

    def __init__(self) -> None:
        self.H_by_camera: dict[int, np.ndarray] = {}

    def pixel_to_court(
        self, camera_id: int, point_pixels: tuple[float, float]
    ) -> tuple[float, float]:
        """
        Convert pixel (u, v) to court (x_ft, y_ft).

        Returns (-1.0, -1.0) if the camera has no registered homography.
        """
        if camera_id not in self.H_by_camera:
            return -1.0, -1.0

        H = self.H_by_camera[camera_id]
        src = np.array([[[point_pixels[0], point_pixels[1]]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src, H)
        return float(dst[0][0][0]), float(dst[0][0][1])
