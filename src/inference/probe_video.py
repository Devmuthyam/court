"""
GStreamer OSD probe for video (file) mode.

Replaces the 190-line osd_sink_pad_buffer_probe() from final_system_dual.py
with a structured, single-responsibility implementation.

Responsibilities of this probe (unchanged from original):
  1. Extract detections from DeepStream batch metadata.
  2. Select best ball detection per camera.
  3. Update Kalman tracker.
  4. Detect bounce and call line-calling engine.
  5. Render bounding box, status text, Kalman circle, calibration boundaries.
  6. Emit periodic frame-count stats.

What is NOT in this probe:
  - Benchmark metrics (handled by MetricsHooks)
  - Calibration setup (done at startup)
  - Pipeline construction

Performance: No objects are created per detection beyond the Detection
dataclass (which is a frozen slots dataclass — cheaper than a dict).
The pyds display_meta pool avoids GC pressure for OSD rendering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from src.benchmarking.metrics import MetricsHooks, NullMetrics
from src.geometry.bounds import COURT_LENGTH_FT, COURT_WIDTH_FT
from src.geometry.homography import HomographyMapper
from src.inference.metadata import best_ball, iter_frames
from src.tracking.multi_tracker import MultiTracker
from src.visualization.osd_helpers import (
    calibration_boundary_lines,
    draw_circle,
    draw_lines,
)

if TYPE_CHECKING:
    pass

# Tiled display boundary between left and right camera (pixels)
_LEFT_CAM_BOUNDARY_X = 960

# How many frames to display IN/OUT status after a bounce
_STATUS_DISPLAY_FRAMES = 30

# Colours: (R, G, B, A)
_COLOUR_BOX_LEFT   = (0.0, 1.0, 0.0, 1.0)   # green
_COLOUR_BOX_RIGHT  = (1.0, 1.0, 0.0, 1.0)   # yellow
_COLOUR_CIRCLE_LEFT  = (0.0, 0.5, 1.0, 1.0) # blue
_COLOUR_CIRCLE_RIGHT = (0.0, 1.0, 1.0, 1.0) # cyan
_COLOUR_BOUND_LEFT   = (0.0, 1.0, 0.0, 1.0) # green
_COLOUR_BOUND_RIGHT  = (1.0, 1.0, 0.0, 1.0) # yellow


@dataclass
class VideoProbeContext:
    """
    All state needed by the probe. Passed as u_data to add_probe().

    Explicit context object eliminates global state and makes testing possible.
    """
    tracker:    MultiTracker
    mapper:     HomographyMapper
    calib_data: dict
    threshold:  float = 0.25
    metrics:    MetricsHooks = None  # type: ignore[assignment]
    frame_count: int = 0
    total_detections: int = 0

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = NullMetrics()


def make_video_probe(ctx: VideoProbeContext):
    """
    Return a GStreamer pad probe function bound to ctx.

    Returning a closure (rather than a method) avoids the 'self' lookup
    overhead on every frame.
    """
    def _probe(pad: Gst.Pad, info: Gst.PadProbeInfo, _u_data) -> Gst.PadProbeReturn:
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        for frame_info, detections, frame_meta, batch_meta in iter_frames(gst_buffer):
            ctx.frame_count += 1
            ctx.metrics.on_frame_start(frame_info.source_id, frame_info.frame_num)

            # Separate detections into left-cam (cx < 960) and right-cam (cx >= 960)
            left_dets  = [d for d in detections if d.cx < _LEFT_CAM_BOUNDARY_X]
            right_dets = [d for d in detections if d.cx >= _LEFT_CAM_BOUNDARY_X]

            for cam_id, cam_dets in ((0, left_dets), (1, right_dets)):
                hit = best_ball(cam_dets, ctx.threshold)

                if hit is not None:
                    # PARALLAX FIX: use bottom-center as ground contact point
                    ctx.tracker.update(cam_id, hit.cx, hit.cy_bottom)
                    ctx.total_detections += 1
                    ctx.metrics.on_inference_done(cam_id, 1)

                    tracker = ctx.tracker.get(cam_id)

                    # Line-calling on bounce
                    if tracker.is_bouncing:
                        fx, fy = ctx.mapper.pixel_to_court(cam_id, (hit.cx, hit.cy_bottom))
                        is_in  = (0.0 <= fx <= COURT_WIDTH_FT and
                                  0.0 <= fy <= COURT_LENGTH_FT)
                        status = "BOUNCE IN" if is_in else "BOUNCE OUT"
                        print(
                            f"[BOUNCE Frame {ctx.frame_count}] "
                            f"Cam {cam_id} | "
                            f"Pos: ({fx:.1f}ft, {fy:.1f}ft) | {status}"
                        )
                        tracker.last_status       = status
                        tracker.last_status_frames = _STATUS_DISPLAY_FRAMES
                        tracker.last_bounce_pos   = (fx, fy)
                        ctx.metrics.on_bounce(cam_id)

                    ctx.metrics.on_tracking_done(cam_id, tracker.found)
                else:
                    ctx.tracker.miss(cam_id)
                    ctx.metrics.on_tracking_done(cam_id, False)

            # --- OSD rendering ---
            _render_bboxes(detections, ctx, frame_meta)
            _render_kalman_circles(ctx, batch_meta, frame_meta)
            _render_boundaries(ctx.calib_data, batch_meta, frame_meta)

            ctx.metrics.on_frame_complete()

            if ctx.frame_count % 60 == 0:
                print(
                    f"Stats: {ctx.frame_count} frames, "
                    f"{ctx.total_detections} detections."
                )

        return Gst.PadProbeReturn.OK

    return _probe


# ---------------------------------------------------------------------------
# Rendering helpers (called from within the probe — pyds objects still valid)
# ---------------------------------------------------------------------------

def _render_bboxes(detections, ctx: VideoProbeContext, frame_meta) -> None:
    """
    Apply bounding-box styling to the raw pyds object metadata.

    Non-ball detections are hidden (border_width=0).
    Best ball per camera gets a coloured box and status text.
    This function re-walks the raw obj_meta_list to apply styles,
    which pyds requires (we cannot apply styles to our Detection snapshots).
    """
    import pyds  # local import to avoid top-level pyds dependency in tests

    left_best  = best_ball([d for d in detections if d.cx < _LEFT_CAM_BOUNDARY_X],  ctx.threshold)
    right_best = best_ball([d for d in detections if d.cx >= _LEFT_CAM_BOUNDARY_X], ctx.threshold)

    # Re-iterate raw pyds metadata for styling (pyds objects only valid here)
    l_obj = frame_meta.obj_meta_list
    while l_obj is not None:
        try:
            obj = pyds.NvDsObjectMeta.cast(l_obj.data)
        except StopIteration:
            break

        cx = obj.rect_params.left + obj.rect_params.width / 2.0
        cam_id = 0 if cx < _LEFT_CAM_BOUNDARY_X else 1

        is_best = (
            (cam_id == 0 and left_best  is not None and abs(cx - left_best.cx)  < 1.0) or
            (cam_id == 1 and right_best is not None and abs(cx - right_best.cx) < 1.0)
        )

        if is_best and obj.class_id == 0:
            obj.rect_params.border_width = 3
            colour = _COLOUR_BOX_LEFT if cam_id == 0 else _COLOUR_BOX_RIGHT
            obj.rect_params.border_color.set(*colour)

            tracker = ctx.tracker.get(cam_id)
            if tracker.last_status_frames > 0:
                obj.text_params.display_text = tracker.last_status
                obj.text_params.font_params.font_size = 12
                obj.text_params.set_bg_clr = 1
                if "IN" in tracker.last_status:
                    obj.text_params.text_bg_clr.set(0.0, 0.8, 0.0, 0.7)
                else:
                    obj.text_params.text_bg_clr.set(0.8, 0.0, 0.0, 0.7)
                tracker.last_status_frames -= 1
            else:
                obj.text_params.display_text = "Tracking..."
                obj.text_params.font_params.font_size = 8
                obj.text_params.set_bg_clr = 1
                obj.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)

            obj.text_params.x_offset = int(obj.rect_params.left)
            obj.text_params.y_offset = max(0, int(obj.rect_params.top) - 20)
            obj.text_params.font_params.font_name = "Serif"
            obj.text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
        else:
            obj.rect_params.border_width = 0
            obj.text_params.display_text = ""

        try:
            l_obj = l_obj.next
        except StopIteration:
            break


def _render_kalman_circles(ctx: VideoProbeContext, batch_meta, frame_meta) -> None:
    for cam_id, tracker in ctx.tracker.items():
        if tracker.found:
            sx, sy = tracker.predict()
            colour = _COLOUR_CIRCLE_LEFT if cam_id == 0 else _COLOUR_CIRCLE_RIGHT
            draw_circle(batch_meta, frame_meta, sx, sy, radius=14, color=colour)


def _render_boundaries(calib_data: dict, batch_meta, frame_meta) -> None:
    for cam_key, colour in (
        ("left_camera",  _COLOUR_BOUND_LEFT),
        ("right_camera", _COLOUR_BOUND_RIGHT),
    ):
        if cam_key not in calib_data:
            continue
        segs = calibration_boundary_lines(calib_data, cam_key)
        draw_lines(batch_meta, frame_meta, segs, color=colour)
