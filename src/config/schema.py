"""
Typed configuration dataclasses for the pickleball detection system.

All magic numbers, paths, and tuning parameters are declared here.
Scripts are config consumers only — they never own configuration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class InferConfig:
    """nvinfer / TensorRT inference settings."""
    config_file: str = "DeepStream-Yolo/config_infer_primary_yolo26_fp16.txt"
    confidence_threshold: float = 0.25
    # Tracker
    tracker_config: str = "configs/tracker_config.txt"


@dataclass
class StreamMuxConfig:
    """nvstreammux settings — differ between video and live modes."""
    width: int = 960
    height: int = 800
    batch_size: int = 2
    # Video mode: 40000 µs (files deliver frames reliably)
    # Live mode:   5000 µs (USB cameras must not accumulate latency)
    batched_push_timeout: int = 40_000
    live_source: bool = False
    # Unified memory prevents CUDA illegal address on Jetson
    nvbuf_memory_type: int = 4


@dataclass
class TilerConfig:
    """nvmultistreamtiler settings."""
    rows: int = 1
    columns: int = 2

    @property
    def width(self) -> int:
        return self.columns * 960

    @property
    def height(self) -> int:
        return self.rows * 800


@dataclass
class VideoSourceConfig:
    """Config for filesrc-based dual-video mode."""
    left_video: str = ""
    right_video: str = ""
    # H.264 decoder backpressure buffer — prevents stalls with slow software encoder
    num_extra_surfaces: int = 24


@dataclass
class LiveSourceConfig:
    """Config for v4l2src-based live USB dual-camera mode."""
    cam0_device: str = "/dev/video0"
    cam1_device: str = "/dev/video2"
    # Arducam outputs MJPEG at 100 FPS; hardware crop removes 160px letterbox
    capture_width: int = 1280
    capture_height: int = 800
    capture_fps: int = 100
    crop_left: int = 160
    crop_width: int = 960
    crop_height: int = 800


@dataclass
class RecordConfig:
    """x264enc output settings for video-record mode."""
    output_path: str = ""
    bitrate_kbps: int = 20_000
    speed_preset: str = "superfast"
    tune: str = "zerolatency"
    # Queue buffer depth before software encoder (2s @ 30fps)
    queue_max_buffers: int = 60


@dataclass
class CalibrationConfig:
    """Homography calibration source."""
    # Path to court_calib.json — loaded at startup
    json_path: str = "configs/court_calib.json"


@dataclass
class BenchmarkConfig:
    """Live benchmark output settings."""
    duration_seconds: int = 300
    csv_output: str = "live_benchmark_results.csv"
    enable_tegrastats: bool = True
    tegrastats_interval_ms: int = 1000


@dataclass
class PipelineConfig:
    """Top-level config consumed by PipelineManager."""
    mode: Literal["video", "live"] = "video"
    headless: bool = False

    infer: InferConfig = field(default_factory=InferConfig)
    streammux: StreamMuxConfig = field(default_factory=StreamMuxConfig)
    tiler: TilerConfig = field(default_factory=TilerConfig)

    # Populated by entrypoint based on mode
    video_source: Optional[VideoSourceConfig] = None
    live_source: Optional[LiveSourceConfig] = None
    record: Optional[RecordConfig] = None
    calibration: Optional[CalibrationConfig] = None
    benchmark: Optional[BenchmarkConfig] = None
