"""Shared process policy for isolated per-example evaluation workers."""

from __future__ import annotations

import multiprocessing
import importlib
from typing import Any


def evaluation_process_context() -> Any:
    """Prefer fork where available, otherwise use the platform default context."""
    methods = multiprocessing.get_all_start_methods()
    if "fork" in methods:
        return multiprocessing.get_context("fork")
    return multiprocessing.get_context()


class WorkerResourceMonitor:
    """Best-effort child RSS and system-memory monitoring via psutil."""

    def __init__(self, pid: int) -> None:
        self.peak_rss_bytes: int | None = None
        self.peak_system_memory_percent: float | None = None
        try:
            psutil = importlib.import_module("psutil")
            self._process = psutil.Process(pid)
            self._virtual_memory = psutil.virtual_memory
        except Exception:
            self._process = None
            self._virtual_memory = None

    def sample(self) -> float | None:
        if self._process is not None:
            try:
                self.peak_rss_bytes = max(
                    self.peak_rss_bytes or 0,
                    int(self._process.memory_info().rss),
                )
            except Exception:
                self._process = None
        current_percent: float | None = None
        if self._virtual_memory is not None:
            try:
                current_percent = float(self._virtual_memory().percent)
                self.peak_system_memory_percent = max(
                    self.peak_system_memory_percent or 0.0,
                    current_percent,
                )
            except Exception:
                self._virtual_memory = None
        return current_percent
