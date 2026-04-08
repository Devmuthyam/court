"""
Live USB camera source pipeline builder.

Encapsulates the v4l2src → capsfilter → jpegparse → jpegdec → nvvideoconvert
→ capsfilter chain from live_benchmark_dual.py.

Key design decisions (preserved from original):
  - SOFTWARE JPEG decode (jpegdec): Arducam hardware JPEG decoder crashes under
    burst load. Software decoding is more forgiving.
  - Hardware crop via nvvideoconvert src-crop: removes the 160px letterbox
    from the 1280px Arducam frame, yielding a clean 960px centre crop with
    no quality loss.
  - compute-hw=1: VIC hardware path for format conversion + crop.
  - Output is NVMM NV12 so no CPU-GPU copy is needed before streammux.

The capture_fps_probe is attached to the nvvideoconvert srcpad (after the
crop, before streammux) to measure real delivered frames per camera.
"""
from __future__ import annotations

from typing import Callable

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from src.config.schema import LiveSourceConfig
from src.utils.gst_helpers import make_element


def build_live_sources(
    config: LiveSourceConfig,
    pipeline: Gst.Pipeline,
    streammux: Gst.Element,
    on_capture_frame: Callable[[int], None] | None = None,
) -> None:
    """
    Add two v4l2 sources to the pipeline and link them to streammux.

    on_capture_frame(source_id) is called on every buffer from each camera —
    used for per-camera FPS measurement.
    """
    _build_one(0, config.cam0_device, config, pipeline, streammux, on_capture_frame)
    _build_one(1, config.cam1_device, config, pipeline, streammux, on_capture_frame)


def _build_one(
    index: int,
    device: str,
    config: LiveSourceConfig,
    pipeline: Gst.Pipeline,
    streammux: Gst.Element,
    on_capture_frame: Callable[[int], None] | None,
) -> None:
    source = make_element("v4l2src", f"source-{index}")
    source.set_property("device",       device)
    source.set_property("io-mode",      2)      # MMAP
    source.set_property("do-timestamp", True)

    # Demand MJPEG at target resolution and FPS
    caps_in = Gst.Caps.from_string(
        f"image/jpeg, width={config.capture_width}, "
        f"height={config.capture_height}, "
        f"framerate={config.capture_fps}/1"
    )
    caps_filter_in = make_element("capsfilter", f"caps-in-{index}")
    caps_filter_in.set_property("caps", caps_in)

    jpegparse = make_element("jpegparse",     f"jpegparse-{index}")
    jpegdec   = make_element("jpegdec",       f"jpegdec-{index}")

    # Hardware crop + GPU memory upload
    nvvidconv = make_element("nvvideoconvert", f"vidconv-{index}")
    nvvidconv.set_property("compute-hw", 1)
    nvvidconv.set_property(
        "src-crop",
        f"{config.crop_left}:0:{config.crop_width}:{config.crop_height}",
    )

    # NVMM NV12 output for streammux
    caps_out = Gst.Caps.from_string(
        f"video/x-raw(memory:NVMM), format=NV12, "
        f"width={config.crop_width}, height={config.crop_height}"
    )
    caps_filter_out = make_element("capsfilter", f"nvmm-caps-{index}")
    caps_filter_out.set_property("caps", caps_out)

    for el in (source, caps_filter_in, jpegparse, jpegdec, nvvidconv, caps_filter_out):
        pipeline.add(el)

    source.link(caps_filter_in)
    caps_filter_in.link(jpegparse)
    jpegparse.link(jpegdec)
    jpegdec.link(nvvidconv)
    nvvidconv.link(caps_filter_out)

    # Link to streammux
    sinkpad = streammux.get_request_pad(f"sink_{index}")
    srcpad  = caps_filter_out.get_static_pad("src")

    # Attach per-camera FPS probe before linking
    if on_capture_frame is not None:
        _attach_capture_probe(srcpad, index, on_capture_frame)

    srcpad.link(sinkpad)


def _attach_capture_probe(
    pad: Gst.Pad,
    source_id: int,
    callback: Callable[[int], None],
) -> None:
    """Lightweight buffer probe that calls callback(source_id) each frame."""
    def _probe(pad: Gst.Pad, info: Gst.PadProbeInfo, sid: int) -> Gst.PadProbeReturn:
        callback(sid)
        return Gst.PadProbeReturn.OK

    pad.add_probe(Gst.PadProbeType.BUFFER, _probe, source_id)
