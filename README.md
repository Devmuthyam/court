# Court Analysis System

This project implements a court analysis system using DeepStream and YOLO for object detection and tracking.

## Overview
The system processes video input to detect "sports balls" (specifically pickleball/tennis balls) on a court. It uses a custom-trained YOLO model executed via DeepStream for real-time performance on NVIDIA Jetson devices. It performs homography mapping to translate 2D pixel coordinates to 3D/2D court coordinates (feet) to determine if a ball lands "IN" or "OUT".

## Prerequisites
- NVIDIA Jetson device (e.g., Orin Nano)
- DeepStream SDK 7.1
- Python 3.8+
- `pyds` (DeepStream Python bindings)
- `gi` (GObject Introspection)
- `cv2` (OpenCV)
- `numpy`

## Setup

1.  **DeepStream-Yolo**: The system relies on the `DeepStream-Yolo` repository.
    The repository has been cloned into `DeepStream-Yolo/`.

2.  **Custom Parser Compilation**:
    The custom YOLO parser `libnvdsinfer_custom_impl_Yolo.so` has been compiled in `DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/`.
    If you need to recompile:
    ```bash
    cd DeepStream-Yolo/nvdsinfer_custom_impl_Yolo
    make CUDA_VER=12.6
    ```

## Usage

To run the system:

```bash
python3 final_system.py
```

### Configuration
- **Input Video**: Default is `sample1.mp4`. Change `VIDEO_PATH` in `final_system.py`.
- **DeepStream Config**: `DeepStream-Yolo/config_infer_primary_yoloV8.txt`.
- **Model Engine**: `model_b2_gpu0_fp32.engine` (located in the root directory).
- **Calibration**: Camera calibration points are defined in `final_system.py` under `calib_data`.

## Logic
1.  **Detection**: Detects class ID 32 (sports ball).
2.  **Tracking**: Uses a Kalman Filter to smooth ball trajectory.
3.  **Mapping**: Maps pixel coordinates to court coordinates (feet).
4.  **Logic**: Determines if the ball is within court boundaries (20x44 ft).
