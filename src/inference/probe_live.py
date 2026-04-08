"""
GStreamer OSD probe for live (USB camera) benchmark mode.

Replaces inference_fps_probe() from live_benchmark_dual.py.

Responsibilities (unchanged from original):
  1. Update inference frame count.
  2. Extract detection primitives (no pyds objects leave this scope).
  3. Push frame snapshot to metrics worker (non-blocking).
  4. Render per-camera FPS overlay text.

What is deliberately NOT here:
  - Kalman tracking (not needed in benchmark mode)
  - Homography / line calling (not needed in benchmark mode)
  - Blocking operations of any kind

Performance note:
  The probe runs in the GStreamer bus thread. Any blocking operation here
  would stall the entire pipeline. All stats work happens in the metrics
  worker thread via a bounded queue.
"""
from __future__ import annotations

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from src.benchmarking.metrics import LiveBenchmarkMetrics
from src.inference.metadata import iter_frames
from src.visualization.osd_helpers import draw_text


def make_live_probe(metrics: LiveBenchmarkMetrics):
    """
    Return a GStreamer pad probe function bound to a LiveBenchmarkMetrics instance.
    """
    def _probe(pad: Gst.Pad, info: Gst.PadProbeInfo, _u_data) -> Gst.PadProbeReturn:
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        metrics_obj = metrics  # local ref avoids closure cell lookup each frame

        for frame_info, detections, frame_meta, batch_meta in iter_frames(gst_buffer):
            source_id = frame_info.source_id

            metrics_obj.on_frame_start(source_id, frame_info.frame_num)
            metrics_obj.on_inference_done(source_id, len(detections))

            cap_fps   = metrics_obj.get_capture_fps(source_id)
            track_fps = metrics_obj.get_tracking_fps()

            # OSD overlay: still safe here — we are inside the probe scope
            draw_text(
                batch_meta, frame_meta,
                text=f"Cam {source_id}  Cap: {cap_fps:.1f} FPS  |  Track: {track_fps:.1f} FPS",
                x=10, y=12,
                font_size=12,
                bg_color=(0.0, 0.0, 0.0, 1.0),
            )

            metrics_obj.on_frame_complete()

        return Gst.PadProbeReturn.OK

    return _probe
