"""
Output sink factory.

Three sink modes, previously copy-pasted across four files:
  - DISPLAY:  nveglglessink (Jetson EGL display)
  - HEADLESS: fakesink      (benchmark / SSH / CI)
  - RECORD:   x264enc → h264parse → qtmux → filesink

Record mode inserts explicit memory-format conversion and a frame buffer queue
to absorb the latency of software H.264 encoding on Orin Nano (no NVENC).
"""
from __future__ import annotations

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from src.config.schema import PipelineConfig, RecordConfig
from src.utils.gst_helpers import link_elements, make_element


def build_sink(
    config: PipelineConfig,
    pipeline: Gst.Pipeline,
    upstream: Gst.Element,
) -> Gst.Element:
    """
    Construct and link the output sink chain.

    upstream: the element immediately before the sink (nvvideoconvert_out).
    Returns the terminal sink element.
    """
    nvvidconv_out = make_element("nvvideoconvert", "nvvidconv_out")
    pipeline.add(nvvidconv_out)
    upstream.link(nvvidconv_out)

    if config.record and config.record.output_path:
        return _build_record_sink(config.record, pipeline, nvvidconv_out)

    return _build_display_sink(config.headless, pipeline, nvvidconv_out)


def _build_display_sink(
    headless: bool,
    pipeline: Gst.Pipeline,
    upstream: Gst.Element,
) -> Gst.Element:
    if headless:
        sink = make_element("fakesink", "sink")
    else:
        sink = make_element("nveglglessink", "sink")
    sink.set_property("sync", 0)
    pipeline.add(sink)
    upstream.link(sink)
    return sink


def _build_record_sink(
    record: RecordConfig,
    pipeline: Gst.Pipeline,
    upstream: Gst.Element,
) -> Gst.Element:
    """
    x264enc software encoding path for Jetson Orin Nano (no NVENC).

    Memory transition path: NVMM → I420 (system) → x264enc → qtmux → filesink.
    The queue absorbs encoding latency so the inference pipeline doesn't stall.
    """
    # VIC hardware handles NVMM→system memory transition
    upstream.set_property("compute-hw", 1)
    upstream.set_property("nvbuf-memory-type", 4)

    caps_filter = make_element("capsfilter", "caps_filter")
    caps_filter.set_property("caps", Gst.Caps.from_string("video/x-raw, format=I420"))

    queue_record = make_element("queue", "queue_record")
    queue_record.set_property("max-size-buffers", record.queue_max_buffers)

    encoder  = make_element("x264enc",   "h264-encoder")
    encoder.set_property("bitrate",      record.bitrate_kbps)
    encoder.set_property("speed-preset", record.speed_preset)
    encoder.set_property("tune",         record.tune)

    parser    = make_element("h264parse", "h264-parser")
    container = make_element("qtmux",     "muxer_out")
    sink      = make_element("filesink",  "sink")
    sink.set_property("location", record.output_path)

    elements = (caps_filter, queue_record, encoder, parser, container, sink)
    for el in elements:
        pipeline.add(el)

    # upstream (nvvidconv_out) → caps_filter → queue_record → x264enc → …
    link_elements(upstream, caps_filter, queue_record, encoder, parser, container, sink)
    return sink
