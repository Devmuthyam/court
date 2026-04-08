"""
Video file source pipeline builder.

Encapsulates the filesrc → qtdemux → h264parse → nvv4l2decoder → nvvideoconvert → queue
chain that was previously duplicated in final_system_dual.py.

Each source is independently constructed and linked to nvstreammux via a
request pad (sink_{index}). Dynamic pad linking handles qtdemux's late
video pad emission.
"""
from __future__ import annotations

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from src.config.schema import VideoSourceConfig
from src.utils.gst_helpers import make_element


def build_video_sources(
    config: VideoSourceConfig,
    pipeline: Gst.Pipeline,
    streammux: Gst.Element,
) -> None:
    """
    Add left (index=0) and right (index=1) file sources to the pipeline
    and link them to streammux.
    """
    _build_one(0, config.left_video,  config, pipeline, streammux)
    _build_one(1, config.right_video, config, pipeline, streammux)


def _build_one(
    index: int,
    filepath: str,
    config: VideoSourceConfig,
    pipeline: Gst.Pipeline,
    streammux: Gst.Element,
) -> None:
    source   = make_element("filesrc",       f"source-{index}")
    demux    = make_element("qtdemux",       f"demux-{index}")
    parser   = make_element("h264parse",     f"parse-{index}")
    decoder  = make_element("nvv4l2decoder", f"decode-{index}")
    nvvidconv = make_element("nvvideoconvert", f"nvvidconv-{index}")
    queue    = make_element("queue",         f"queue-{index}")

    source.set_property("location", filepath)
    # Extra surfaces prevent backpressure stalls when downstream (e.g. x264enc) is slow
    decoder.set_property("num-extra-surfaces", config.num_extra_surfaces)

    for el in (source, demux, parser, decoder, nvvidconv, queue):
        pipeline.add(el)

    source.link(demux)
    parser.link(decoder)
    decoder.link(nvvidconv)
    nvvidconv.link(queue)

    # Link queue → streammux via request pad
    sinkpad = streammux.get_request_pad(f"sink_{index}")
    srcpad  = queue.get_static_pad("src")
    srcpad.link(sinkpad)

    # qtdemux emits video pad after CAPS negotiation — must link dynamically
    def _on_pad_added(demuxer: Gst.Element, pad: Gst.Pad, target: Gst.Element) -> None:
        if "video" in pad.get_name():
            pad.link(target.get_static_pad("sink"))

    demux.connect("pad-added", _on_pad_added, parser)
