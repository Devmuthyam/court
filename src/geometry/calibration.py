"""
Calibration loader: builds homography matrices from court_calib.json.

Replaces the inline calib_data dict and init_calibration() function that
previously lived in final_system_dual.py and final_system.py.

Using the JSON file as the single source of truth means calibration point
updates require editing one file, not hunting through pipeline scripts.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.geometry.homography import HomographyMapper


# Mapping from JSON key → camera id integer
_CAMERA_KEY_MAP = {
    "left_camera":  0,
    "right_camera": 1,
}


def load_calibration(json_path: str | Path, mapper: HomographyMapper) -> None:
    """
    Read calibration JSON and populate mapper.H_by_camera in-place.

    JSON format (same as existing court_calib.json):
    {
      "left_camera":  {"src_pixels": [[u,v],...], "dst_court": [[x,y],...]},
      "right_camera": {"src_pixels": [[u,v],...], "dst_court": [[x,y],...]}
    }

    Supports legacy key names "src" / "dst" produced by get_clicks.py as well.
    """
    data = json.loads(Path(json_path).read_text())

    for key, cam_id in _CAMERA_KEY_MAP.items():
        if key not in data:
            continue
        cam = data[key]
        # Accept both naming conventions
        src_raw = cam.get("src_pixels") or cam.get("src")
        dst_raw = cam.get("dst_court")  or cam.get("dst")

        src = np.array(src_raw, dtype=np.float32)
        dst = np.array(dst_raw, dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        mapper.H_by_camera[cam_id] = H


def load_calibration_inline(
    calib_data: dict,
    mapper: HomographyMapper,
) -> None:
    """
    Populate mapper from an inline dict (for scripts that don't have a JSON).

    calib_data format:
    {
      "left_camera":  {"src": [[u,v],...], "dst": [[x,y],...]},
      "right_camera": {"src": [[u,v],...], "dst": [[x,y],...]}
    }
    """
    for key, cam_id in _CAMERA_KEY_MAP.items():
        if key not in calib_data:
            continue
        src = np.array(calib_data[key]["src"], dtype=np.float32)
        dst = np.array(calib_data[key]["dst"], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        mapper.H_by_camera[cam_id] = H
