#!/bin/bash
# =============================================================================
# Pickleball Court Analysis System — Jetson Setup Script
# Run this script once after cloning the repo on a new Jetson device.
# Usage: bash setup.sh
# =============================================================================

set -e  # Exit immediately on any error

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEEPSTREAM_YOLO_DIR="$REPO_DIR/DeepStream-Yolo"
ONNX_PATH="$DEEPSTREAM_YOLO_DIR/yolov8s.onnx"
PARSER_DIR="$DEEPSTREAM_YOLO_DIR/nvdsinfer_custom_impl_Yolo"

echo ""
echo "======================================================"
echo "  Pickleball Court Analysis — First-Time Jetson Setup"
echo "======================================================"
echo ""

# -------------------------------------------------------------------
# STEP 1: Detect CUDA version
# -------------------------------------------------------------------
echo "[1/4] Detecting CUDA version..."
if command -v nvcc &> /dev/null; then
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+' | head -1)
    CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
    CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)
    echo "      Found CUDA $CUDA_VER"
else
    echo "      WARNING: nvcc not found. Defaulting to CUDA 12.6"
    CUDA_VER="12.6"
    CUDA_MAJOR="12"
    CUDA_MINOR="6"
fi

# -------------------------------------------------------------------
# STEP 2: Install Python dependencies
# -------------------------------------------------------------------
echo ""
echo "[2/4] Installing Python dependencies..."
pip3 install --quiet ultralytics numpy opencv-python
echo "      Done."

# -------------------------------------------------------------------
# STEP 3: Download and export yolov8s.onnx
# -------------------------------------------------------------------
echo ""
echo "[3/4] Downloading and exporting YOLOv8s ONNX model..."

if [ -f "$ONNX_PATH" ]; then
    echo "      yolov8s.onnx already exists, skipping download."
else
    echo "      Exporting yolov8s.onnx via Ultralytics (downloads weights on first use)..."
    python3 - <<'EOF'
from ultralytics import YOLO
import shutil, os

model = YOLO("yolov8s.pt")   # Downloads ~22MB weights from Ultralytics hub
model.export(format="onnx", dynamic=False, simplify=True)

# Move the exported file to the DeepStream-Yolo directory
src = "yolov8s.onnx"
dst = os.path.join("DeepStream-Yolo", "yolov8s.onnx")
if os.path.exists(src):
    shutil.move(src, dst)
    print(f"Moved {src} -> {dst}")
elif os.path.exists(dst):
    print(f"Already in place: {dst}")
else:
    raise FileNotFoundError("Export failed — yolov8s.onnx not found after export.")
EOF
    echo "      ONNX model ready at: $ONNX_PATH"
fi

# -------------------------------------------------------------------
# STEP 4: Compile the custom DeepStream YOLO parser
# -------------------------------------------------------------------
echo ""
echo "[4/4] Compiling custom DeepStream YOLO parser (CUDA_VER=$CUDA_VER)..."

if [ ! -d "$PARSER_DIR" ]; then
    echo "      ERROR: Parser directory not found: $PARSER_DIR"
    echo "      Make sure DeepStream-Yolo is cloned inside the repo."
    exit 1
fi

cd "$PARSER_DIR"
make CUDA_VER="$CUDA_VER"
cd "$REPO_DIR"

SO_FILE="$PARSER_DIR/libnvdsinfer_custom_impl_Yolo.so"
if [ -f "$SO_FILE" ]; then
    echo "      Compiled: $SO_FILE"
else
    echo "      ERROR: Compilation failed — .so file not found."
    exit 1
fi

# -------------------------------------------------------------------
# STEP 5: Set Max Performance Mode
# -------------------------------------------------------------------
echo ""
echo "[5/5] Configuring Jetson for maximum performance..."
echo "      - Setting mode to MAXN (0)"
sudo nvpmodel -m 0
echo "      - Locking clocks to maximum frequency"
# Sustained AI inference will thermally throttle without this system-level lock
sudo jetson_clocks
echo "      Performance mode configured."

# -------------------------------------------------------------------
# DONE
# -------------------------------------------------------------------
echo ""
echo "======================================================"
echo "  Setup Complete!"
echo "======================================================"
echo ""
echo "  Next steps:"
echo "  1. Plug in your video files (e.g., left_cam_split.mp4, right_cam_split.mp4)"
echo "  2. Run the system — TensorRT engine will auto-build on first launch (~3-10 min):"
echo ""
echo "     python3 final_system_dual.py --left left_cam_split.mp4 --right right_cam_split.mp4"
echo "     python3 final_system.py"
echo ""
echo "  Note: Subsequent runs will start instantly (engine is cached)."
echo ""
