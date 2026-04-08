"""
PipelineManager — unified GStreamer pipeline lifecycle owner.

Both run_video.py and run_live.py instantiate this class with different
PipelineConfig objects. The manager handles:
  - Component construction (delegated to source/sink factory modules)
  - Element linking
  - Probe attachment
  - State transitions (NULL → PLAYING → NULL)
  - Bus watching
  - Graceful SIGINT shutdown

This replaces the duplicated main() function in final_system_dual.py and
live_benchmark_dual.py with a single reusable engine.
"""
from __future__ import annotations

import sys
from typing import Optional

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

from src.benchmarking.metrics import (
    LiveBenchmarkMetrics,
    MetricsHooks,
    NullMetrics,
)
from src.config.schema import PipelineConfig
from src.geometry.calibration import load_calibration
from src.geometry.homography import HomographyMapper
from src.inference.probe_live import make_live_probe
from src.inference.probe_video import VideoProbeContext, make_video_probe
from src.pipeline.sink_factory import build_sink
from src.pipeline.source_live import build_live_sources
from src.pipeline.source_video import build_video_sources
from src.tracking.multi_tracker import MultiTracker
from src.utils.gst_helpers import link_elements, make_bus_watch, make_element
from src.utils.signal_handler import install_sigint_handler


class PipelineManager:
    """
    Owns the full GStreamer pipeline lifecycle for both video and live modes.

    Usage:
        mgr = PipelineManager(config)
        mgr.build()
        mgr.run()          # blocks until EOS, error, or SIGINT
        summary = mgr.summary()
    """

    def __init__(self, config: PipelineConfig) -> None:
        self._config  = config
        self._pipeline: Optional[Gst.Pipeline] = None
        self._loop:     Optional[GLib.MainLoop] = None
        self._metrics:  MetricsHooks = NullMetrics()
        self._mapper:   Optional[HomographyMapper] = None
        self._tracker:  Optional[MultiTracker] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> None:
        """Construct all elements, link them, and attach probes."""
        Gst.init(None)
        cfg = self._config

        self._pipeline = Gst.Pipeline()
        self._loop     = GLib.MainLoop()

        # --- Streammux ---
        streammux = make_element("nvstreammux", "muxer")
        streammux.set_property("width",                cfg.streammux.width)
        streammux.set_property("height",               cfg.streammux.height)
        streammux.set_property("batch-size",           cfg.streammux.batch_size)
        streammux.set_property("batched-push-timeout", cfg.streammux.batched_push_timeout)
        streammux.set_property("nvbuf-memory-type",    cfg.streammux.nvbuf_memory_type)
        if cfg.streammux.live_source:
            streammux.set_property("live-source", 1)
        self._pipeline.add(streammux)

        # --- Sources ---
        if cfg.mode == "video":
            assert cfg.video_source, "video_source config required in video mode"
            build_video_sources(cfg.video_source, self._pipeline, streammux)
        else:
            assert cfg.live_source, "live_source config required in live mode"
            self._metrics = LiveBenchmarkMetrics()
            metrics = self._metrics  # type: ignore[assignment]
            build_live_sources(
                cfg.live_source,
                self._pipeline,
                streammux,
                on_capture_frame=metrics.on_frame_start,  # type: ignore[arg-type]
            )

        # --- Inference ---
        pgie = make_element("nvinfer", "pgie")
        pgie.set_property("config-file-path", cfg.infer.config_file)

        # --- Tiler ---
        tiler = make_element("nvmultistreamtiler", "tiler")
        tiler.set_property("rows",    cfg.tiler.rows)
        tiler.set_property("columns", cfg.tiler.columns)
        tiler.set_property("width",   cfg.tiler.width)
        tiler.set_property("height",  cfg.tiler.height)

        # --- OSD ---
        nvosd = make_element("nvdsosd", "osd")
        if cfg.mode == "live":
            nvosd.set_property("display-text", 1)
            nvosd.set_property("display-bbox", 1)

        for el in (pgie, tiler, nvosd):
            self._pipeline.add(el)
        link_elements(streammux, pgie, tiler, nvosd)

        # --- Sink ---
        build_sink(cfg, self._pipeline, nvosd)

        # --- Probe ---
        osd_sink_pad = nvosd.get_static_pad("sink")
        if cfg.mode == "video":
            self._setup_video_probe(osd_sink_pad)
        else:
            probe_fn = make_live_probe(self._metrics)  # type: ignore[arg-type]
            osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, probe_fn, 0)

        # --- Bus & signals ---
        make_bus_watch(self._pipeline, self._loop)
        install_sigint_handler(self._pipeline)

    def run(self) -> None:
        """Set pipeline to PLAYING and block until completion."""
        if self._pipeline is None:
            raise RuntimeError("Call build() before run()")

        ret = self._pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            sys.stderr.write("Failed to set pipeline to PLAYING state.\n")
            sys.exit(1)

        print("Pipeline active.")
        if self._config.mode == "live":
            self._start_benchmark_timer()

        try:
            self._loop.run()
        except Exception as e:
            print(f"Pipeline loop error: {e}")

        self._pipeline.set_state(Gst.State.NULL)

        # Flush async metrics worker
        if isinstance(self._metrics, LiveBenchmarkMetrics):
            self._metrics.flush()

    def teardown(self) -> None:
        """Force pipeline to NULL state (idempotent)."""
        if self._pipeline:
            self._pipeline.set_state(Gst.State.NULL)

    def summary(self) -> str:
        """Return a human-readable run summary."""
        cfg = self._config
        if cfg.mode == "live" and isinstance(self._metrics, LiveBenchmarkMetrics):
            snap = self._metrics.snapshot()
            return (
                f"Tracking FPS: {snap['tracking_fps']:.2f}\n"
                f"Total detections: {snap['total_detections']}\n"
                f"Capture FPS: {snap['capture_fps']}"
            )
        return ""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _setup_video_probe(self, osd_sink_pad: Gst.Pad) -> None:
        cfg = self._config
        assert cfg.calibration, "calibration config required in video mode"

        self._mapper  = HomographyMapper()
        self._tracker = MultiTracker(num_cameras=cfg.streammux.batch_size)
        load_calibration(cfg.calibration.json_path, self._mapper)

        # calib_data is read from JSON so boundary rendering stays consistent
        import json
        from pathlib import Path
        calib_raw = json.loads(Path(cfg.calibration.json_path).read_text())

        ctx = VideoProbeContext(
            tracker=self._tracker,
            mapper=self._mapper,
            calib_data=calib_raw,
            threshold=cfg.infer.confidence_threshold,
            metrics=self._metrics,
        )
        probe_fn = make_video_probe(ctx)
        osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, probe_fn, 0)

    def _start_benchmark_timer(self) -> None:
        """Schedule automatic shutdown after benchmark_duration seconds."""
        cfg = self._config
        if cfg.benchmark is None:
            return
        duration = cfg.benchmark.duration_seconds

        import threading
        import time

        def _timer() -> None:
            time.sleep(duration)
            print(f"\nBenchmark duration ({duration}s) reached. Stopping...")
            if self._loop:
                self._loop.quit()

        t = threading.Thread(target=_timer, daemon=True)
        t.start()
