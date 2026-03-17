# 🏓 Pickleball Court Analysis System

Real-time pickleball ball detection and IN/OUT line-calling system powered by **NVIDIA DeepStream**, **YOLO**, and homography-based court mapping. Designed to run on **NVIDIA Jetson** devices (Orin Nano / Orin NX / AGX Orin).

---

## 📋 Table of Contents
1. [System Requirements](#1-system-requirements)
2. [First-Time Setup on a New Jetson](#2-first-time-setup-on-a-new-jetson)
3. [DeepStream Installation](#3-deepstream-installation)
4. [Calibration Workflow](#4-calibration-workflow)
5. [Running the Scripts](#5-running-the-scripts)
6. [Custom Model ONNX Export](#6-custom-model-onnx-export)
7. [Repository Structure](#7-repository-structure)
8. [Troubleshooting](#8-troubleshooting)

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
| Internet | Required on first setup (to download YOLOv8s model) |

---

## 2. First-Time Setup on a New Jetson

### 2.1 Install DeepStream + pyds first
> Complete [Section 3](#3-deepstream-installation) before running the setup script.

### 2.2 Clone the Repository

```bash
git clone https://github.com/<your-username>/court.git
cd court
```

### 2.3 Run the Setup Script

The `setup.sh` script handles everything in one go:
- Detects your CUDA version automatically
- Installs Python dependencies (`ultralytics`, `numpy`, `opencv-python`)
- **Downloads `yolov8s.pt` from Ultralytics and exports it as `yolov8s.onnx`** — no manual model management needed
- Compiles the custom DeepStream YOLO parser for your device

```bash
bash setup.sh
```

Expected output:
```
[1/4] Detecting CUDA version...        → Found CUDA 12.6
[2/4] Installing Python dependencies...→ Done.
[3/4] Downloading and exporting ONNX...→ yolov8s.onnx ready
[4/4] Compiling custom YOLO parser...  → libnvdsinfer_custom_impl_Yolo.so
```

> ℹ️ The ONNX model (~22MB) is downloaded fresh every time you set up on a new device. No need to store or transfer it.

### 2.4 Add Your Test Videos

Copy any test `.mp4` files you have into the repo directory:
```bash
cp /path/to/your/test_video.mp4 .
```

> Video files are listed in `.gitignore` and are never committed to the repo.

### 2.5 First Run — TensorRT Engine Auto-Build

On the very first run, DeepStream auto-builds a TensorRT engine from `yolov8s.onnx` optimised for your specific device. **This takes 3–10 minutes** but only happens once. Subsequent runs start instantly.

```bash
python3 final_system_dual.py --left left_cam.mp4 --right right_cam.mp4
```

You'll see in the terminal:
```
[NvDsInferYoloCudaEngineGet] Building TensorRT engine...
[NvDsInferYoloCudaEngineGet] Engine saved to ../model_b2_gpu0_fp32.engine
```

---

## 3. DeepStream Installation

These steps are done **once** on a new Jetson before running `setup.sh`.

### 3.1 Install DeepStream SDK 7.1

```bash
sudo apt-get install -y deepstream-7.1
```

Official guide: https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Quickstart.html

Verify:
```bash
deepstream-app --version
```

### 3.2 Install System-Level Python Packages

> ⚠️ Do **not** use `venv` or `conda` — `pyds` and `gi` are system-level packages that must be installed globally.

```bash
sudo apt-get install -y \
    python3-pip \
    python3-gi \
    python3-gi-cairo \
    gir1.2-gst-rtsp-server-1.0 \
    python3-dev \
    libssl-dev \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstrtspserver-1.0-dev \
    libx11-dev
```

### 3.3 Build DeepStream Python Bindings (`pyds`)

The `deepstream_python_apps` directory is already included in this repo:

```bash
cd deepstream_python_apps

# Build gst-python
cd 3rdparty/gst-python/
sudo python3 setup.py install

# Build pyds
cd ../../bindings
sudo python3 setup.py install

cd ../..
```

Verify:
```bash
python3 -c "import pyds; print('pyds OK')"
```

---

## 4. Calibration Workflow

Calibration maps pixel coordinates from each camera to real-world court coordinates (feet). Only redo this if **camera positions change**.

### Step 1 — Generate the Court Map Image

**Dual camera (two separate feeds):**
```bash
python3 save_map_dual.py --left left_cam_split.mp4 --right right_cam_split.mp4
# → Saves: court_map.jpg (1920×800 side-by-side)
```

**Single stitched video:**
```bash
python3 save_map.py
# → Reads VIDEO_PATH in script → Saves: court_map.jpg
```

### Step 2 — Click Calibration Points

```bash
python3 get_clicks.py
```

Click the **4 court corners** in this order:
1. Top-Left → 2. Top-Right → 3. Bottom-Left → 4. Bottom-Right

Copy the printed coordinates and update `calib_data` in `final_system.py` or `final_system_dual.py`.

---

## 5. Running the Scripts

> ⚠️ Always run from the **repository root** so relative paths resolve correctly.

### Dual-Camera System (two separate video files)

```bash
python3 final_system_dual.py --left left_cam.mp4 --right right_cam.mp4
```

### Single-Camera System (one stitched video)

```bash
python3 final_system.py
# Edit VIDEO_PATH inside the script to point to your video file
```

### Script Reference

| Script | Purpose | Input |
|--------|---------|-------|
| `final_system_dual.py` | Main pipeline — dual camera | `--left`, `--right` video args |
| `final_system.py` | Main pipeline — single stitched video | `VIDEO_PATH` (in-script) |
| `save_map_dual.py` | Capture court map frame (dual) | `--left`, `--right` args |
| `save_map.py` | Capture court map frame (single) | `VIDEO_PATH` (in-script) |
| `get_clicks.py` | Interactive calibration point picker | `court_map.jpg` |
| `setup.sh` | First-time Jetson setup | Run once after clone |

---

## 6. Custom Model ONNX Export

> ⚠️ **Critical**: You must use DeepStream-Yolo's export utility — **not** raw `model.export()` from Ultralytics.

The DeepStream-Yolo custom parser (`NvDsInferParseYolo`) expects a specific output tensor format with **6 values per detection**: `[x1, y1, x2, y2, confidence, class_id]`, with end-to-end NMS baked into the ONNX graph.

A raw Ultralytics export produces YOLOv8's native format `(batch, 5, num_anchors)` which the parser **cannot parse**, resulting in **0 detections** even though the engine builds and loads successfully.

### Correct Export Method

```bash
cd DeepStream-Yolo
python3 utils/export_yoloV8.py -w ../best.pt --dynamic
```

This produces a compatible `best.onnx` with the NMS post-processing layer included.

### After Re-exporting

Always delete the cached TensorRT engine so it rebuilds from the new ONNX:
```bash
rm -f model_b*_gpu0_*.engine
```

### Format Comparison

| | Raw Ultralytics Export | DeepStream-Yolo Export |
|---|---|---|
| Output shape | `(1, 5, 18900)` | `(1, 18900, 6)` |
| Format | `[cx, cy, w, h, class_score]` transposed | `[x1, y1, x2, y2, conf, class_id]` |
| NMS | Not included | End-to-end NMS in ONNX |
| Works with parser? | ❌ No — 0 detections | ✅ Yes |

---

## 7. Repository Structure

```
court/
├── court/                               # Core logic module
│   ├── homography.py                    # Pixel-to-court coordinate mapping
│   └── geometry.py                      # Court dimensions (20×44 ft)
│
├── DeepStream-Yolo/                     # DeepStream YOLO integration
│   ├── nvdsinfer_custom_impl_Yolo/      # Custom parser (compiled by setup.sh)
│   ├── config_infer_primary_yoloV8.txt  # DeepStream inference config
│   └── yolov8s.onnx                     # ← Generated by setup.sh (not in Git)
│
├── deepstream_python_apps/              # pyds Python bindings source
│
├── setup.sh                             # 🔧 Run this first on every new Jetson
├── final_system_dual.py                 # 🔴 Main script — dual camera feeds
├── final_system.py                      # 🔴 Main script — single stitched video
├── save_map_dual.py                     # Capture court map (dual video)
├── save_map.py                          # Capture court map (single video)
├── get_clicks.py                        # Interactive calibration tool
│
├── court_calib.json                     # Saved calibration data
├── court_map.jpg                        # Reference court image
├── labels.txt                           # Class labels ("balls" for custom model)
├── lens_calib.json                      # Lens distortion calibration (optional)
├── model_b1_gpu0_fp32.engine            # ← Auto-built on first run (not in Git)
└── *.mp4                                # Video files (not in Git)
```

---

## 8. Troubleshooting

### `ImportError: No module named 'pyds'`
```bash
# Rebuild pyds from source
cd deepstream_python_apps/bindings
sudo python3 setup.py install
```

### `ImportError: No module named 'gi'`
```bash
sudo apt-get install -y python3-gi python3-gi-cairo
```

### `libnvdsinfer_custom_impl_Yolo.so: cannot open shared object file`
```bash
# Re-run setup.sh or manually recompile
cd DeepStream-Yolo/nvdsinfer_custom_impl_Yolo
make CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
```

### Engine errors / TensorRT mismatch
Delete the stale engine and let DeepStream rebuild from ONNX:
```bash
rm model_b2_gpu0_fp32.engine
python3 final_system_dual.py --left left_cam.mp4 --right right_cam.mp4
# Engine rebuilds automatically (~3-10 min)
```

### ONNX export fails during `setup.sh`
```bash
# Ensure internet access, then manually export:
pip3 install ultralytics
python3 -c "from ultralytics import YOLO; YOLO('yolov8s.pt').export(format='onnx')"
mv yolov8s.onnx DeepStream-Yolo/
```

### 0 detections — model runs but no balls detected
This is almost always an **ONNX export format mismatch**. The model's output tensor format doesn't match what the DeepStream-Yolo parser expects.

**Symptoms:**
- Engine builds and loads successfully
- `Stats Update: Processed X frames. Handled 0 ball detections.`
- No debug output from raw detection prints

**Fix:** Re-export using DeepStream-Yolo's utility (see [Section 6](#6-custom-model-onnx-export)):
```bash
cd DeepStream-Yolo
python3 utils/export_yoloV8.py -w ../best.pt --dynamic
cd ..
rm -f model_b*_gpu0_*.engine
python3 final_system_dual.py --left left_cam.mp4 --right right_cam.mp4
```

> ⚠️ **Never** use `model.export()` from Ultralytics directly — it produces an incompatible output format.

### Display not working (headless Jetson)
Change the sink in the script from `nveglglessink` to `fakesink`:
```python
sink = Gst.ElementFactory.make("fakesink", "sink")
```

---

*Last updated: March 2026 | Platform: NVIDIA Jetson JetPack 6.x + DeepStream 7.1*
