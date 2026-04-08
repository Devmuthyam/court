"""
run_video.py — Dual-camera video file entrypoint.

Replaces final_system_dual.py. All logic lives in src/; this file is
intentionally thin: parse args → build config → run pipeline.

Usage:
    python3 apps/run_video.py \\
        --left  /path/to/left_cam.mp4 \\
        --right /path/to/right_cam.mp4 \\
        [--out output.mp4] \\
        [--headless] \\
        [--config DeepStream-Yolo/config_infer_primary_yolo26_fp16.txt] \\
        [--calib configs/court_calib.json]
"""
import sys
from pathlib import Path

# Allow running from repo root without installing as a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.loader import build_video_config, make_video_parser
from src.pipeline.manager import PipelineManager


def main() -> None:
    parser = make_video_parser()
    args   = parser.parse_args()
    config = build_video_config(args)

    mgr = PipelineManager(config)
    mgr.build()
    mgr.run()

    print(mgr.summary())


if __name__ == "__main__":
    main()
