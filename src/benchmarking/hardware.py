"""
TegrastatsMonitor — hardware power/thermal/GPU monitoring on Jetson.

Moved from tegrastats_helper.py. API is identical; import path changes to
src.benchmarking.hardware. The original file is kept as a shim during migration.
"""
from __future__ import annotations

import re
import subprocess
from typing import Any


class TegrastatsMonitor:
    """
    Runs `tegrastats` as a subprocess and parses its output.

    Usage:
        monitor = TegrastatsMonitor(interval_ms=1000)
        monitor.start()
        # ... run pipeline ...
        monitor.stop()
        averages = monitor.get_averages()
    """

    def __init__(self, interval_ms: int = 1000) -> None:
        self.interval_ms = interval_ms
        self._process: subprocess.Popen | None = None
        self.metrics: list[dict[str, Any]] = []

    def start(self) -> None:
        self._process = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def stop(self) -> None:
        if self._process is None:
            return
        try:
            self._process.terminate()
            stdout, _ = self._process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            stdout, _ = self._process.communicate()

        if stdout:
            self._parse_output(stdout)
        self._process = None

    def _parse_output(self, output: str) -> None:
        for line in output.splitlines():
            entry: dict[str, Any] = {}

            m = re.search(r"GR3D_FREQ (\d+)%", line)
            if m:
                entry["gpu_load"] = int(m.group(1))

            m = re.search(r"gpu@([\d.]+)C", line)
            if m:
                entry["temp"] = float(m.group(1))

            m = re.search(r"VDD_IN (\d+)mW/", line)
            if m:
                entry["power"] = int(m.group(1))

            if entry:
                self.metrics.append(entry)

    def get_averages(self) -> dict[str, Any]:
        if not self.metrics:
            return {"gpu_load": 0, "temp": 0.0, "power": 0}

        gpu_vals   = [m["gpu_load"] for m in self.metrics if "gpu_load" in m]
        temp_vals  = [m["temp"]     for m in self.metrics if "temp"     in m]
        power_vals = [m["power"]    for m in self.metrics if "power"    in m]

        return {
            "gpu_load": round(sum(gpu_vals)   / len(gpu_vals),   1) if gpu_vals   else 0,
            "temp":     round(sum(temp_vals)  / len(temp_vals),  1) if temp_vals  else 0.0,
            "power":    round(sum(power_vals) / len(power_vals), 0) if power_vals else 0,
        }
