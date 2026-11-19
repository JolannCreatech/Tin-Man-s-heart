"""Tiny rolling audio analyser used by the desktop visualizer.

It sees the *final mixed block* (after heartbeat, accompaniment and limiting),
so the Qt scope shows the music the listener actually hears.  Analysis is cheap
enough to run at the UI poll rate: a few numpy FFTs over ~1 k samples.
"""

from __future__ import annotations

import threading

import numpy as np

WAVE_POINTS = 256
SPECTRUM_BINS = 64
PHASE_POINTS = 128
XY_POINTS = 256


class AudioMonitor:
    """Thread-safe stereo tap with waveform, spectrum and phase snapshots."""

    def __init__(self, sample_rate: int = 48_000, history: int = 1024) -> None:
        self.sample_rate = int(sample_rate)
        self.history = int(history)
        self._buffer = np.zeros((self.history, 2), dtype=np.float32)
        self._index = 0
        self._count = 0
        self._lock = threading.Lock()

    def push(self, block: np.ndarray) -> None:
        """Append one mixed playback block (called from the audio thread)."""

        data = np.asarray(block, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, np.newaxis]
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        if data.shape[1] < 2:
            return
        n = min(len(data), self.history)
        if n <= 0:
            return
        chunk = data[-n:, :2]
        with self._lock:
            end = self._index + n
            if end <= self.history:
                self._buffer[self._index : end] = chunk
            else:
                first = self.history - self._index
                self._buffer[self._index:] = chunk[:first]
                self._buffer[: n - first] = chunk[first:]
            self._index = end % self.history
            self._count = min(self.history, self._count + n)

    def _ordered(self) -> np.ndarray:
        with self._lock:
            if self._count == 0:
                return np.zeros((0, 2), dtype=np.float32)
            if self._count < self.history:
                out = self._buffer[: self._count].copy()
            else:
                out = np.concatenate(
                    (self._buffer[self._index :], self._buffer[: self._index]), axis=0
                )
        return out

    @staticmethod
    def _analytic(signal: np.ndarray) -> np.ndarray:
        """NumPy-only Hilbert transform (no scipy import on the UI path)."""

        n = len(signal)
        spectrum = np.fft.fft(signal)
        spectrum[n // 2 + 1 :] = 0.0
        if n % 2 == 0:
            spectrum[n // 2] = 0.0
        return np.fft.ifft(2.0 * spectrum)

    def snapshot(self) -> dict:
        data = self._ordered()
        if data.size == 0:
            return {
                "wave_left": [0.0] * WAVE_POINTS,
                "wave_right": [0.0] * WAVE_POINTS,
                "spectrum": [0.0] * SPECTRUM_BINS,
                "phase": [0.0] * PHASE_POINTS,
                "xy": [[0.0, 0.0]],
                "rms": 0.0,
                "peak": 0.0,
                "bands": [0.0, 0.0, 0.0],
            }

        mono = data.mean(axis=1)
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        rms = float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0

        wave_idx = np.linspace(0, len(mono) - 1, min(WAVE_POINTS, len(mono))).astype(int)
        wave_left = [float(v) for v in data[wave_idx, 0]]
        wave_right = [float(v) for v in data[wave_idx, 1]]

        segment = mono[-min(1024, len(mono)) :]
        spectrum: list[float] = [0.0] * SPECTRUM_BINS
        bands = [0.0, 0.0, 0.0]
        if len(segment) >= 16:
            windowed = segment * np.hanning(len(segment))
            magnitudes = np.abs(np.fft.rfft(windowed))
            edges = np.linspace(0, len(magnitudes), SPECTRUM_BINS + 1).astype(int)
            values = []
            for i in range(SPECTRUM_BINS):
                lo = edges[i]
                hi = max(lo + 1, edges[i + 1])
                values.append(float(np.max(magnitudes[lo:hi])) if lo < len(magnitudes) else 0.0)
            reference = max(values) or 1.0
            spectrum = [min(1.0, value / reference) for value in values]

            freqs = np.fft.rfftfreq(len(segment), 1.0 / self.sample_rate)
            band_limits = ((0.0, 250.0), (250.0, 2000.0), (2000.0, 20000.0))
            for i, (low, high) in enumerate(band_limits):
                mask = (freqs >= low) & (freqs < high)
                if np.any(mask):
                    bands[i] = min(1.0, float(np.max(magnitudes[mask])) / reference)

        phase: list[float] = [0.0] * PHASE_POINTS
        if len(mono) >= 32:
            analytic = self._analytic(mono[-min(256, len(mono)) :])
            unwrapped = np.unwrap(np.angle(analytic))
            unwrapped = (unwrapped - unwrapped[0]) / np.pi
            phase_idx = np.linspace(
                0, len(unwrapped) - 1, min(PHASE_POINTS, len(unwrapped))
            ).astype(int)
            sampled = unwrapped[phase_idx]
            phase[: len(sampled)] = [float(v) for v in sampled]

        xy_idx = np.linspace(0, len(data) - 1, min(XY_POINTS, len(data))).astype(int)
        xy = [[float(data[i, 0]), float(data[i, 1])] for i in xy_idx]

        return {
            "wave_left": wave_left,
            "wave_right": wave_right,
            "spectrum": spectrum,
            "phase": phase,
            "xy": xy,
            "rms": rms,
            "peak": peak,
            "bands": bands,
        }
