"""
GStreamer element factory helpers.

Eliminates the repeated boilerplate pattern:
    el = Gst.ElementFactory.make("elem-type", "elem-name")
    if not el:
        sys.stderr.write(...)
        sys.exit(1)

across final_system_dual.py, final_system.py, benchmark_system.py, save_map.py.
"""
from __future__ import annotations

import sys
from typing import Callable

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib  # noqa: E402  (gi must be set up first)


def make_element(elem_type: str, name: str) -> Gst.Element:
    """
    Create a GStreamer element and exit on failure.

    On Jetson, missing plugins are a common cause of silent failures.
    Exiting immediately with a clear message beats debugging a NULL dereference.
    """
    el = Gst.ElementFactory.make(elem_type, name)
    if el is None:
        sys.stderr.write(
            f"[gst_helpers] Failed to create element '{elem_type}' named '{name}'.\n"
            "Check that the required GStreamer plugin is installed.\n"
        )
        sys.exit(1)
    return el


def link_elements(*elements: Gst.Element) -> None:
    """
    Link a sequence of elements left-to-right.

    Raises RuntimeError if any link fails so callers get a meaningful error
    rather than a cryptic 'pipeline failed to set PLAYING' message.
    """
    for a, b in zip(elements, elements[1:]):
        if not a.link(b):
            raise RuntimeError(
                f"[gst_helpers] Failed to link {a.get_name()} → {b.get_name()}"
            )


def add_and_link(pipeline: Gst.Pipeline, *elements: Gst.Element) -> None:
    """Add all elements to the pipeline then link them in sequence."""
    for el in elements:
        pipeline.add(el)
    link_elements(*elements)


def make_bus_watch(
    pipeline: Gst.Pipeline,
    loop: GLib.MainLoop,
    on_error: Callable[[str, str], None] | None = None,
) -> None:
    """
    Attach a standard EOS / ERROR bus watcher to pipeline.

    on_error(err_str, debug_str) is called before loop.quit() if provided.
    """
    def _bus_call(bus: Gst.Bus, message: Gst.Message, _loop: GLib.MainLoop) -> bool:
        t = message.type
        if t == Gst.MessageType.EOS:
            sys.stdout.write("End of stream.\n")
            _loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            sys.stderr.write(f"GStreamer error: {err}: {debug}\n")
            if on_error:
                on_error(str(err), str(debug))
            _loop.quit()
        return True

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", _bus_call, loop)
