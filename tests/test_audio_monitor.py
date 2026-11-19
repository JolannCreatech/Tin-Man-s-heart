"""Audio monitor: the spectrum display's data source."""

from __future__ import annotations

import numpy as np
import pytest

from diastole.audio.monitor import AudioMonitor


def test_monitor_handles_silence() -> None:
    viz = AudioMonitor().snapshot()
    assert viz["rms"] == 0.0
    assert viz["peak"] == 0.0
    assert len(viz["spectrum"]) == 64
    assert set(viz) == {"spectrum", "rms", "peak", "bands"}


def test_monitor_extracts_spectrum_and_levels() -> None:
    monitor = AudioMonitor(sample_rate=48_000)
    t = np.arange(960, dtype=np.float32) / 48_000.0
    left = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    right = 0.4 * np.sin(2 * np.pi * 330.0 * t)
    for _ in range(3):
        monitor.push(np.column_stack((left, right)))

    viz = monitor.snapshot()
    assert viz["rms"] > 0.1
    assert 0.3 < viz["peak"] < 0.7
    assert len(viz["spectrum"]) == 64
    assert max(viz["spectrum"]) > 0.5
    assert viz["bands"][0] > 0.0  # 220 Hz is in the low band


def test_monitor_accepts_mono_and_wraps() -> None:
    monitor = AudioMonitor(history=64)
    monitor.push(np.full(40, 0.25, dtype=np.float32))
    monitor.push(np.full(40, -0.25, dtype=np.float32))
    viz = monitor.snapshot()
    assert len(viz["spectrum"]) == 64
    assert viz["peak"] == pytest.approx(0.25)
