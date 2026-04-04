import subprocess
import csv
import os
import time
from tegrastats_helper import TegrastatsMonitor

# --- CONFIGURATIONS ---
VIDEO_PATH = "/home/chetan/Desktop/court/left_cam_split.mp4"
TEST_DURATION = 300 # seconds per test
CSV_OUTPUT = "benchmark_results.csv"

# Configuration Template
CONFIG_TEMPLATE = """
[property]
gpu-id=0
infer-dims=3;640;640
net-scale-factor=0.0039215697906911373
model-color-format=0
onnx-file={onnx_file}
model-engine-file=model_b{batch_size}_gpu0_{precision_str}_{model_name}.engine
batch-size={batch_size}
network-mode={network_mode}
num-detected-classes=1
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=1
parse-bbox-func-name=NvDsInferParseYolo
custom-lib-path=DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so
engine-create-func-name=NvDsInferYoloCudaEngineGet

[class-attrs-all]
nms-iou-threshold=0.45
pre-cluster-threshold=0.25
topk=300
"""

# Test Matrix
tests = [
    {"model": "yolov8n", "onnx": "best-2.onnx", "precision": "fp32", "mode": 0},
    {"model": "yolov8n", "onnx": "best-2.onnx", "precision": "fp16", "mode": 2},
    {"model": "yolov11n", "onnx": "bestv11.onnx", "precision": "fp32", "mode": 0},
    {"model": "yolov11n", "onnx": "bestv11.onnx", "precision": "fp16", "mode": 2},
    {"model": "yolo11boundingboxes", "onnx": "bestboundingboxes.onnx", "precision": "fp32", "mode": 0},
    {"model": "yolo11boundingboxes", "onnx": "bestboundingboxes.onnx", "precision": "fp16", "mode": 2},
    {"model": "yolo26n", "onnx": "bestyolo26.onnx", "precision": "fp32", "mode": 0},
    {"model": "yolo26n", "onnx": "bestyolo26.onnx", "precision": "fp16", "mode": 2},
]

def run_benchmark(test_config):
    model_name = test_config['model']
    onnx_filename = test_config['onnx']
    precision = test_config['precision']
    mode = test_config['mode']

    print(f"\n>>> TESTING: {model_name} @ {precision.upper()} ...")

    # 1. Create Temp Config
    config_path = f"config_benchmark_{model_name}_{precision}.txt"
    with open(config_path, 'w') as f:
        f.write(CONFIG_TEMPLATE.format(
            onnx_file=f"DeepStream-Yolo/{onnx_filename}",
            batch_size=2,
            precision_str=precision,
            model_name=model_name,
            network_mode=mode
        ))

    # 2. Start Hardware Monitoring
    monitor = TegrastatsMonitor(interval_ms=1000)
    monitor.start()

    # 3. Run DeepStream Pipeline
    timeout_val = TEST_DURATION + 2400 # Extra 40 mins for engine build
    python_bin = "/usr/bin/python3"
    cmd = [
        python_bin, "benchmark_system.py",
        "--config", config_path,
        "--video", VIDEO_PATH,
        "--duration", str(TEST_DURATION)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_val)
        output = result.stdout
        error = result.stderr
        print(error) # Always print stderr for debug
        if result.returncode != 0:
            print(f"    ERROR: Process exited with code {result.returncode}")
    except subprocess.TimeoutExpired as e:
        print("Test timed out!")
        if hasattr(e, 'stderr') and e.stderr:
            print(e.stderr.decode('utf-8') if isinstance(e.stderr, bytes) else e.stderr)
        output = ""

    # 4. Stop Monitoring
    monitor.stop()
    stats = monitor.get_averages()

    # 5. Parse Metrics
    metrics = {"FPS": 0.0, "AvgConf": 0.0, "DetRate%": 0.0, "Bounces": 0, "TrackDrops": 0, "AvgLife": 0.0}
    for line in output.split('\n'):
        if "BENCHMARK_RESULTS" in line:
            parts = line.split('|')
            for p in parts:
                for k in metrics.keys():
                    if p.startswith(k + ":"):
                        metrics[k] = float(p.split(':')[1])

    print(f"    Result: {metrics['FPS']:.2f} FPS | {stats['power']}mW | {stats['gpu_load']}% Load | Conf: {metrics['AvgConf']:.2f}")

    engine_name = f"model_b2_gpu0_{precision}_{model_name}.engine"

    return {
        "Model": model_name,
        "Precision": precision.upper(),
        "Engine": engine_name,
        "Avg_FPS": round(metrics['FPS'], 2),
        "Avg_GPU_Load_%": stats['gpu_load'],
        "Avg_Power_mW": stats['power'],
        "Avg_Temp_C": stats['temp'],
        "Avg_Conf": round(metrics['AvgConf'], 4),
        "Det_Rate_%": round(metrics['DetRate%'], 2),
        "Bounces": int(metrics['Bounces']),
        "Track_Drops": int(metrics['TrackDrops']),
        "Avg_TrackLife": round(metrics['AvgLife'], 1)
    }

def main():
    results = []
    
    # Initialize CSV
    file_exists = os.path.isfile(CSV_OUTPUT)
    with open(CSV_OUTPUT, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Precision", "Engine", "Avg_FPS", "Avg_GPU_Load_%", "Avg_Power_mW", "Avg_Temp_C", "Avg_Conf", "Det_Rate_%", "Bounces", "Track_Drops", "Avg_TrackLife"])
        if not file_exists:
            writer.writeheader()

        for t in tests:
            res = run_benchmark(t)
            results.append(res)
            writer.writerow(res)
            f.flush() # Ensure it's saved even if crash

    print(f"\n--- BENCHMARK COMPLETE ---")
    print(f"Results saved to: {CSV_OUTPUT}")

if __name__ == "__main__":
    main()
