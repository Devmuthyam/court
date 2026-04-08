"""
run_live.py — Live USB dual-camera benchmark entrypoint.

Replaces live_benchmark_dual.py. All logic lives in src/; this file is
intentionally thin: parse args → build config → run pipeline → write CSV.

Usage:
    python3 apps/run_live.py \\
        [--cam0 /dev/video0] \\
        [--cam1 /dev/video2] \\
        [--duration 300] \\
        [--headless] \\
        [--config DeepStream-Yolo/config_infer_primary_yolo26_fp16.txt] \\
        [--csv live_benchmark_results.csv]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmarking.csv_writer import write_live_result
from src.benchmarking.hardware import TegrastatsMonitor
from src.benchmarking.metrics import LiveBenchmarkMetrics
from src.config.loader import build_live_config, make_live_parser
from src.pipeline.manager import PipelineManager


def main() -> None:
    parser = make_live_parser()
    args   = parser.parse_args()
    config = build_live_config(args)

    mgr = PipelineManager(config)
    mgr.build()

    # Hardware monitor runs alongside the pipeline
    hw_monitor: TegrastatsMonitor | None = None
    if config.benchmark and config.benchmark.enable_tegrastats:
        hw_monitor = TegrastatsMonitor(
            interval_ms=config.benchmark.tegrastats_interval_ms
        )
        hw_monitor.start()

    mgr.run()  # blocks until timer or SIGINT

    if hw_monitor:
        hw_monitor.stop()
        hw_stats = hw_monitor.get_averages()
    else:
        hw_stats = {"gpu_load": 0, "temp": 0.0, "power": 0}

    # Collect final metrics
    assert isinstance(mgr._metrics, LiveBenchmarkMetrics)
    snap = mgr._metrics.snapshot()

    print("\n--- LIVE BENCHMARK SUMMARY ---")
    print(f"Cam 0 Capture FPS : {snap['capture_fps'].get(0, 0.0):.2f}")
    print(f"Cam 1 Capture FPS : {snap['capture_fps'].get(1, 0.0):.2f}")
    print(f"Tracking FPS      : {snap['tracking_fps']:.2f}")
    print(f"Avg Power         : {hw_stats['power']} mW")
    print(f"Avg GPU Load      : {hw_stats['gpu_load']} %")
    print(f"Total Detections  : {snap['total_detections']}")

    if config.benchmark:
        write_live_result(
            config.benchmark.csv_output,
            model="yolo11n960",
            precision="FP16",
            cam0_fps=snap["capture_fps"].get(0, 0.0),
            cam1_fps=snap["capture_fps"].get(1, 0.0),
            tracking_fps=snap["tracking_fps"],
            hw_stats=hw_stats,
            total_detections=snap["total_detections"],
        )
        print(f"Results appended to: {config.benchmark.csv_output}")


if __name__ == "__main__":
    main()
