"""
pyds metadata extraction utilities.

The DeepStream Python bindings (pyds) have strict lifetime rules:
  - pyds objects (NvDsFrameMeta, NvDsObjectMeta) are only valid inside the probe.
  - Do NOT store or pass pyds objects across thread boundaries.
  - Convert to plain Python primitives immediately.

Centralising extraction here means all probes use the same iteration pattern,
and pyds API changes only need to be fixed in one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pyds

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst


@dataclass(frozen=True, slots=True)
class Detection:
    """
    Immutable primitive snapshot of one detected object.

    Using a NamedTuple-like frozen dataclass avoids dict allocation overhead
    while keeping field names readable in downstream code.
    """
    class_id:   int
    confidence: float
    left:       float
    top:        float
    width:      float
    height:     float

    @property
    def cx(self) -> float:
        """Horizontal center of bounding box."""
        return self.left + self.width / 2.0

    @property
    def cy_center(self) -> float:
        """Vertical center of bounding box."""
        return self.top + self.height / 2.0

    @property
    def cy_bottom(self) -> float:
        """
        Bottom edge of bounding box.

        Used as the contact-point estimate for homography (parallax fix):
        the ball's lowest visible pixel best represents where it touches the
        ground plane, reducing perspective error.
        """
        return self.top + self.height


@dataclass(frozen=True, slots=True)
class FrameInfo:
    """Primitive snapshot of one frame's metadata."""
    source_id: int
    frame_num:  int


def iter_frames(gst_buffer: Gst.Buffer) -> Iterator[tuple[FrameInfo, list[Detection]]]:
    """
    Iterate over all frames and their detections in a batch buffer.

    Yields (FrameInfo, [Detection, ...]) pairs.
    All returned objects are plain Python — safe to use after the probe returns.
    """
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list

    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        info = FrameInfo(
            source_id=int(frame_meta.source_id),
            frame_num=int(frame_meta.frame_num),
        )

        detections: list[Detection] = []
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj = pyds.NvDsObjectMeta.cast(l_obj.data)
                detections.append(Detection(
                    class_id=int(obj.class_id),
                    confidence=float(obj.confidence),
                    left=float(obj.rect_params.left),
                    top=float(obj.rect_params.top),
                    width=float(obj.rect_params.width),
                    height=float(obj.rect_params.height),
                ))
            except StopIteration:
                break
            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        yield info, detections, frame_meta, batch_meta  # type: ignore[misc]

        try:
            l_frame = l_frame.next
        except StopIteration:
            break


def best_ball(detections: list[Detection], threshold: float = 0.25) -> Detection | None:
    """
    Return the highest-confidence class-0 detection above threshold, or None.

    Matches the original "keep best_objs[cam_id] by confidence" logic.
    """
    candidates = [d for d in detections if d.class_id == 0 and d.confidence >= threshold]
    return max(candidates, key=lambda d: d.confidence, default=None)
