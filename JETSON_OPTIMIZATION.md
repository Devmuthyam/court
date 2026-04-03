# 🚀 NVIDIA Jetson Optimization Guide

This guide covers specialized configurations and fixes for running the Pickleball Court Analysis system efficiently on NVIDIA Jetson hardware (JetPack 6.x / DeepStream 7.1).

---

## 🛠️ 1. Model Export (DeepStream Compatibility)
Standard YOLOv8/v11 ONNX exports from Ultralytics lack the specific post-processing layers (concatenation of boxes, scores, and labels) required by the custom DeepStream parser.

**Always use the custom export script:**
```bash
python3 DeepStream-Yolo/utils/export_yoloV8.py -w your_model.pt --dynamic --simplify
```
*Note: This creates a model with a single output node containing `[x1, y1, x2, y2, confidence, classId]` per detection.*

---

## ⚡ 2. GPU Load Optimization
Running inference on every frame in Full Precision (FP32) can peg the Jetson GPU at 95%+. Use these settings in `config_infer_primary_yoloV8.txt` to reduce load to ~55-60%:

| Setting | Value | Rationale |
| :--- | :--- | :--- |
| `network-mode` | `2` | Enables **FP16 (Half Precision)** hardware acceleration. |
| `interval` | `2` | Runs inference on every **3rd frame**. (The Kalman Filter in the script handles the gaps). |

---

## 💾 3. Fixing the "Engine Rebuild" Loop
DeepStream sometimes fails to cache the TensorRT engine if paths are relative or naming is inconsistent.

**Best Practice**: Use an **absolute path** for the `model-engine-file` in your config:
```ini
[property]
...
onnx-file=bestv11.onnx
model-engine-file=/home/chetan/Desktop/court/DeepStream-Yolo/model_b2_gpu0_fp16_bestv11.engine
```
*Tip: The first run with a new model WILL take 5-10 minutes to build. Subsequent runs will be instant if this path is absolute and reachable.*

---

## 🧠 4. Memory Management (OOM Fixes)
If the system fails with `Failed to allocate buffers` or `Error 12`, your Jetson is out of RAM. Clear the system caches before running heavy DeepStream pipelines:

```bash
# Clear stray processes and system RAM caches
pkill -f python3
sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches
```

---

## 🏗️ 5. Custom Parser Compilation
If you get `NVDSINFER_CUSTOM_LIB_FAILED`, ensure the parser is compiled for your specific CUDA version:
```bash
export CUDA_VER=12.6
make -C DeepStream-Yolo/nvdsinfer_custom_impl_Yolo clean
make -C DeepStream-Yolo/nvdsinfer_custom_impl_Yolo
```
