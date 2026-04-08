"""
CSV result writer for live benchmark runs.

Extracted from live_benchmark_dual.py main(). Centralizing this means both
the live entrypoint and the benchmark master can write consistent output.
"""
from __future__ import annotations

import csv
import os
from typing import Any


LIVE_FIELDNAMES = [
    "Test_Type",
    "Model",
    "Precision",
    "Cam0_Cap_FPS",
    "Cam1_Cap_FPS",
    "Tracking_FPS",
    "Avg_GPU_Load_%",
    "Avg_Power_mW",
    "Total_Detections",
]


def write_live_result(
    csv_path: str,
    *,
    model: str,
    precision: str,
    cam0_fps: float,
    cam1_fps: float,
    tracking_fps: float,
    hw_stats: dict[str, Any],
    total_detections: int,
) -> None:
    """Append one row to the live benchmark CSV, writing a header if needed."""
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LIVE_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "Test_Type":        "LIVE_USB",
            "Model":            model,
            "Precision":        precision,
            "Cam0_Cap_FPS":     round(cam0_fps, 2),
            "Cam1_Cap_FPS":     round(cam1_fps, 2),
            "Tracking_FPS":     round(tracking_fps, 2),
            "Avg_GPU_Load_%":   hw_stats.get("gpu_load", 0),
            "Avg_Power_mW":     hw_stats.get("power", 0),
            "Total_Detections": total_detections,
        })
