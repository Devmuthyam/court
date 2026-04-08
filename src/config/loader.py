"""
Config loader: builds PipelineConfig from CLI args.

Keeps arg-parsing logic out of PipelineManager and entrypoints thin.
"""
from __future__ import annotations

import argparse
from typing import Optional

from src.config.schema import (
    BenchmarkConfig,
    CalibrationConfig,
    InferConfig,
    LiveSourceConfig,
    PipelineConfig,
    RecordConfig,
    StreamMuxConfig,
    VideoSourceConfig,
)

# Default video paths — override via CLI or env
_DEFAULT_LEFT  = "/home/chetan/Desktop/court/left_cam_split.mp4"
_DEFAULT_RIGHT = "/home/chetan/Desktop/court/right_cam_split.mp4"
_DEFAULT_CONFIG = "DeepStream-Yolo/config_infer_primary_yolo26_fp16.txt"


def build_video_config(args: argparse.Namespace) -> PipelineConfig:
    """Construct a PipelineConfig for video (file) mode from parsed CLI args."""
    record: Optional[RecordConfig] = None
    if args.out:
        record = RecordConfig(output_path=args.out)

    return PipelineConfig(
        mode="video",
        headless=args.headless,
        infer=InferConfig(config_file=args.config),
        streammux=StreamMuxConfig(
            width=960,
            height=800,
            batch_size=2,
            batched_push_timeout=40_000,
            live_source=False,
        ),
        video_source=VideoSourceConfig(
            left_video=args.left,
            right_video=args.right,
        ),
        record=record,
        calibration=CalibrationConfig(json_path=args.calib),
    )


def build_live_config(args: argparse.Namespace) -> PipelineConfig:
    """Construct a PipelineConfig for live (USB camera) mode from parsed CLI args."""
    return PipelineConfig(
        mode="live",
        headless=args.headless,
        infer=InferConfig(config_file=args.config),
        streammux=StreamMuxConfig(
            width=960,
            height=800,
            batch_size=2,
            batched_push_timeout=5_000,   # tight timeout for live USB sources
            live_source=True,
        ),
        live_source=LiveSourceConfig(
            cam0_device=args.cam0,
            cam1_device=args.cam1,
        ),
        benchmark=BenchmarkConfig(
            duration_seconds=args.duration,
            csv_output=args.csv,
        ),
    )


def make_video_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pickleball Dual-Camera Video Mode")
    p.add_argument("--left",     default=_DEFAULT_LEFT,    help="Left video path")
    p.add_argument("--right",    default=_DEFAULT_RIGHT,   help="Right video path")
    p.add_argument("--out",      default="",               help="Output AVI path (record mode)")
    p.add_argument("--headless", action="store_true",      help="Run without display")
    p.add_argument("--config",   default=_DEFAULT_CONFIG,  help="nvinfer config file")
    p.add_argument("--calib",    default="configs/court_calib.json", help="Calibration JSON")
    return p


def make_live_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pickleball Live Camera Benchmark")
    p.add_argument("--cam0",     default="/dev/video0",    help="First camera device")
    p.add_argument("--cam1",     default="/dev/video2",    help="Second camera device")
    p.add_argument("--duration", type=int, default=300,    help="Benchmark duration (seconds)")
    p.add_argument("--headless", action="store_true",      help="Run without display")
    p.add_argument("--config",   default=_DEFAULT_CONFIG,  help="nvinfer config file")
    p.add_argument("--csv",      default="live_benchmark_results.csv", help="CSV output path")
    return p
