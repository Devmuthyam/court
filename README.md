# 🏓 Pickleball Court Analysis System

Real-time pickleball ball detection and IN/OUT line-calling system powered by **NVIDIA DeepStream**, **YOLO**, and homography-based court mapping. Designed to run on **NVIDIA Jetson** devices (Orin Nano / Orin NX / AGX Orin).

---

## 📋 Table of Contents
1. [System Requirements](#1-system-requirements)
2. [Clone the Repository](#2-clone-the-repository)
3. [Environment Setup](#3-environment-setup)
4. [DeepStream Setup](#4-deepstream-setup)
5. [Build the Custom YOLO Parser](#5-build-the-custom-yolo-parser)
6. [Calibration Workflow](#6-calibration-workflow)
7. [Running the Scripts](#7-running-the-scripts)
8. [Repository Structure](#8-repository-structure)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. System Requirements

| Component | Requirement |
|-----------|-------------|
| Hardware | NVIDIA Jetson (Orin Nano / Orin NX / AGX Orin) |
| JetPack | 6.x (includes CUDA 12.x, cuDNN, TensorRT) |
| DeepStream | 7.1 |
| Python | 3.8 – 3.10 |
| OpenCV | 4.x (with GStreamer support) |
| GStreamer | 1.0 (included with JetPack) |

---

## 2. Clone the Repository

```bash
git clone https://github.com/<your-username>/court.git
cd court
```

> **Note:** Large video files (`*.mp4`) and the TensorRT engine (`*.engine`) are **not** tracked by Git (see `.gitignore`). You must transfer them manually (see [step 2.1](#21-transfer-large-files)).

### 2.1 Transfer Large Files

From your old machine, copy the following files into the `court/` repo directory on the Jetson:

```bash
# Run on your OLD machine
scp left_cam_split.mp4 right_cam_split.mp4 dual-cam.mp4 sample*.mp4 test.mp4 \
    model_b2_gpu0_fp32.engine court_map.jpg court_calib.json \
    <jetson-user>@<jetson-ip>:/path/to/court/
```

> The `.engine` file is **device-specific**. If the Jetson hardware is **different** from the one used to generate the engine, you must re-export it from the ONNX model using TensorRT (see step 5).

---

## 3. Environment Setup

All Python scripts must be run **without a virtual environment** because `pyds` (DeepStream Python bindings) and `gi` (GObject Introspection) are system-level packages installed by DeepStream. Do **not** use `venv` or `conda` for this project.

### 3.1 Install System Python Dependencies

```bash
sudo apt-get update
sudo apt-get install -y \
    python3-pip \
    python3-gi \
    python3-gi-cairo \
    gir1.2-gst-rtsp-server-1.0 \
    python3-opencv \
    python3-numpy
```

### 3.2 Install pip Packages

```bash
pip3 install numpy opencv-python
```

> `gi` and `pyds` are **system-installed packages** and should NOT be installed via pip.

---

## 4. DeepStream Setup

### 4.1 Install DeepStream SDK 7.1

Follow the official NVIDIA guide for your JetPack version:  
https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Quickstart.html

```bash
# Install DeepStream via apt (recommended for Jetson)
sudo apt-get install -y deepstream-7.1
```

Verify installation:
```bash
deepstream-app --version
```

### 4.2 Install DeepStream Python Bindings (`pyds`)

The `deepstream_python_apps` directory is already cloned in this repo. Build `pyds` from source:

```bash
cd deepstream_python_apps

# Install build dependencies
sudo apt-get install -y python3-dev libssl-dev libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev libgstrtspserver-1.0-dev libx11-dev \
    python3-gi python3-gi-cairo

# Install gst-python
cd 3rdparty/gst-python/
sudo python3 setup.py install

# Build pyds
cd ../../bindings
sudo python3 setup.py install

cd ../..
```

Verify `pyds` is available:
```bash
python3 -c "import pyds; print('pyds OK')"
```

---

## 5. Build the Custom YOLO Parser

The custom DeepStream YOLO parser shared library must be compiled on **each new device**.

```bash
cd DeepStream-Yolo/nvdsinfer_custom_impl_Yolo

# Check your CUDA version first
nvcc --version

# Compile (replace 12.6 with your actual CUDA version, e.g., 12.2)
make CUDA_VER=12.6

cd ../..
```

This generates `libnvdsinfer_custom_impl_Yolo.so` which is referenced by the DeepStream config file.

### 5.1 Re-export TensorRT Engine (if hardware changed)

If the Jetson model is different from the one the `.engine` file was built on:

```bash
cd DeepStream-Yolo

# Export from ONNX (ensure your model .onnx file is present)
python3 utils/export_det.py --weights yolov8.onnx --dynamic

# The engine will be auto-built by DeepStream on first run (nvinfer will handle it)
cd ..
```

---

## 6. Calibration Workflow

Calibration maps pixel coordinates from each camera to real-world court coordinates (in feet). You only need to redo this if the **camera positions change**.

### Step 1 — Generate the Court Map Image

**For a single-camera (stitched) video:**
```bash
python3 save_map.py
# Reads: sample1.mp4  →  Saves: court_map.jpg
```

**For dual separate camera feeds:**
```bash
python3 save_map_dual.py --left left_cam_split.mp4 --right right_cam_split.mp4
# Saves: court_map.jpg (side-by-side 1920x800)
```

### Step 2 — Click Calibration Points

```bash
python3 get_clicks.py
```

Follow the on-screen instructions to click **4 corners** in this order:
1. Top-Left
2. Top-Right
3. Bottom-Left
4. Bottom-Right

Copy the printed coordinates and update the `calib_data` dictionary in the relevant script (`final_system.py` or `final_system_dual.py`).

---

## 7. Running the Scripts

> ⚠️ Always run from the **repository root directory** so relative paths (e.g., `DeepStream-Yolo/config_infer_primary_yoloV8.txt`) resolve correctly.

### 7.1 Single-Camera System (stitched dual-cam video)

```bash
python3 final_system.py
```

- **Input**: `sample1.mp4` (default — edit `VIDEO_PATH` inside the script to change it)
- **Output**: Live display window with IN/OUT overlay + terminal output

### 7.2 Dual-Camera System (two separate video files)

```bash
python3 final_system_dual.py --left left_cam_split.mp4 --right right_cam_split.mp4
```

- **Input**: Two separate H.264 MP4 files
- **Output**: Side-by-side tiled display (1920×800) with color-coded ball tracking per camera

### 7.3 Script Reference

| Script | Purpose | Key Inputs |
|--------|---------|------------|
| `final_system.py` | Main pipeline — single stitched video | `VIDEO_PATH` (in-script) |
| `final_system_dual.py` | Main pipeline — dual separate cameras | `--left`, `--right` args |
| `save_map.py` | Capture court map frame (single video) | `VIDEO_PATH` (in-script) |
| `save_map_dual.py` | Capture court map frame (dual video) | `--left`, `--right` args |
| `get_clicks.py` | Interactive calibration point picker | `court_map.jpg` |

---

## 8. Repository Structure

```
court/
├── court/                          # Core logic module
│   ├── __init__.py
│   ├── homography.py               # Pixel-to-court coordinate mapping
│   └── geometry.py                 # Court dimensions (20×44 ft)
│
├── DeepStream-Yolo/                # DeepStream YOLO integration
│   ├── nvdsinfer_custom_impl_Yolo/ # Custom parser (must compile with `make`)
│   └── config_infer_primary_yoloV8.txt  # DeepStream inference config
│
├── deepstream_python_apps/         # pyds Python bindings source
│
├── final_system.py                 # 🔴 Main script — single stitched video
├── final_system_dual.py            # 🔴 Main script — dual camera feeds
├── save_map.py                     # Capture court map (single video)
├── save_map_dual.py                # Capture court map (dual video)
├── get_clicks.py                   # Interactive calibration tool
│
├── model_b2_gpu0_fp32.engine       # TensorRT engine (device-specific, not in Git)
├── court_calib.json                # Saved calibration data
├── court_map.jpg                   # Reference court image
│
└── *.mp4                           # Video files (not in Git — transfer manually)
```

---

## 9. Troubleshooting

### `ImportError: No module named 'pyds'`
```bash
# Verify pyds is installed at the system level
python3 -c "import pyds"
# If it fails, rebuild from deepstream_python_apps/bindings/ (see Section 4.2)
```

### `ImportError: No module named 'gi'`
```bash
sudo apt-get install -y python3-gi python3-gi-cairo
```

### `libnvdsinfer_custom_impl_Yolo.so: cannot open shared object file`
```bash
# Recompile the parser for this device
cd DeepStream-Yolo/nvdsinfer_custom_impl_Yolo
make CUDA_VER=<your-cuda-version>
```

### Engine file fails to load / TensorRT errors
The `.engine` file is **device- and TensorRT-version-specific**. Re-run the model export on the new Jetson (see Section 5.1).

### GStreamer pipeline errors (`no element "nvv4l2decoder"`)
Ensure DeepStream 7.1 is correctly installed:
```bash
sudo apt-get install --reinstall deepstream-7.1
```

### Display not working (headless Jetson)
Change the sink in the script from `nveglglessink` to `fakesink` for headless operation:
```python
sink = Gst.ElementFactory.make("fakesink", "sink")
```

---

*Last updated: February 2026 | Platform: NVIDIA Jetson JetPack 6.x + DeepStream 7.1*
