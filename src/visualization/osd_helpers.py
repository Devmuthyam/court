"""
nvds OSD display-meta helpers.

Wraps the verbose pyds display-meta API into readable one-liners.
All functions operate on objects obtained from the probe context —
they are only valid within the probe scope.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import pyds

if TYPE_CHECKING:
    pass


def draw_circle(
    batch_meta,
    frame_meta,
    cx: float,
    cy: float,
    radius: int = 14,
    border_width: int = 3,
    color: tuple[float, float, float, float] = (0.0, 0.5, 1.0, 1.0),
) -> None:
    """Draw a circle approximated as a bounding-box rect via display meta."""
    display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
    display_meta.num_rects = 1
    rect = display_meta.rect_params[0]
    rect.left         = cx - radius
    rect.top          = cy - radius
    rect.width        = radius * 2
    rect.height       = radius * 2
    rect.border_width = border_width
    rect.border_color.set(*color)
    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)


def draw_lines(
    batch_meta,
    frame_meta,
    segments: list[tuple[int, int, int, int]],
    line_width: int = 3,
    color: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
) -> None:
    """
    Draw a set of line segments via display meta.

    segments: list of (x1, y1, x2, y2) tuples.
    At most 8 lines per display_meta (nvds limit).
    """
    for chunk_start in range(0, len(segments), 8):
        chunk = segments[chunk_start:chunk_start + 8]
        dm = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        dm.num_lines = len(chunk)
        for i, (x1, y1, x2, y2) in enumerate(chunk):
            lp = dm.line_params[i]
            lp.x1 = x1
            lp.y1 = y1
            lp.x2 = x2
            lp.y2 = y2
            lp.line_width = line_width
            lp.line_color.set(*color)
        pyds.nvds_add_display_meta_to_frame(frame_meta, dm)


def draw_text(
    batch_meta,
    frame_meta,
    text: str,
    x: int,
    y: int,
    font_size: int = 12,
    font_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    bg_color: tuple[float, float, float, float] | None = (0.0, 0.0, 0.0, 1.0),
) -> None:
    """Render a text label at (x, y) via display meta."""
    dm = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
    dm.num_labels = 1
    txt = dm.text_params[0]
    txt.display_text = text
    txt.x_offset = x
    txt.y_offset = y
    txt.font_params.font_name  = "Serif"
    txt.font_params.font_size  = font_size
    txt.font_params.font_color.set(*font_color)
    if bg_color is not None:
        txt.set_bg_clr = 1
        txt.text_bg_clr.set(*bg_color)
    pyds.nvds_add_display_meta_to_frame(frame_meta, dm)


def calibration_boundary_lines(
    calib_data: dict,
    cam_key: str,
) -> list[tuple[int, int, int, int]]:
    """
    Build the 4 edge segments of a calibration quadrilateral.

    Vertices are ordered: [TL, TR, BL, BR] (0-indexed).
    Edges: TL→TR, TR→BR, BR→BL, BL→TL.
    """
    src = calib_data[cam_key]["src"]
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    return [
        (int(src[p1][0]), int(src[p1][1]), int(src[p2][0]), int(src[p2][1]))
        for p1, p2 in edges
    ]
