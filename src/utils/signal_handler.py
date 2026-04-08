"""
SIGINT handler for graceful GStreamer pipeline shutdown.

Sends EOS so file-writing sinks (filesink, qtmux) flush their buffers before
exit. Without this, recorded files are often corrupted on Ctrl+C.
"""
from __future__ import annotations

import signal
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst


def install_sigint_handler(pipeline: "Gst.Pipeline") -> None:
    """Register a SIGINT handler that sends EOS to the pipeline."""
    def _handler(sig: int, frame: object) -> None:
        print("\nCtrl+C pressed. Sending EOS to pipeline...")
        pipeline.send_event(_get_gst().Event.new_eos())

    signal.signal(signal.SIGINT, _handler)


def _get_gst():
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    return Gst
